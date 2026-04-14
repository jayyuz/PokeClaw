// Copyright 2026 PokeClaw (agents.io). All rights reserved.
// Licensed under the Apache License, Version 2.0.

package io.agents.pokeclaw.server.llm

import android.content.Context
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.gson.Gson
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import fi.iki.elonen.NanoHTTPD
import io.agents.pokeclaw.agent.llm.LocalModelManager
import io.agents.pokeclaw.utils.XLog
import java.io.ByteArrayInputStream
import java.util.UUID
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * OpenAI-compatible HTTP server backed by LiteRT-LM on-device inference.
 *
 * Runs inside a dedicated `:llm` process and serves:
 *   POST /v1/chat/completions   — chat completion (non-streaming & SSE streaming)
 *   GET  /v1/models             — list loaded models
 *   GET  /health                — health check
 *
 * This is a **standalone** module. It does NOT share any state with the main-process
 * EngineHolder / LocalModelRuntime / LocalLlmClient.
 */
class LocalLlmServer(
    private val context: Context,
    port: Int = DEFAULT_PORT,
    private val maxContextLength: Int = DEFAULT_MAX_TOKENS,
) : NanoHTTPD("127.0.0.1", port) {

    companion object {
        private const val TAG = "LocalLlmServer"
        const val DEFAULT_PORT = 8086
        private const val MIME_JSON = "application/json"
        private const val MIME_SSE = "text/event-stream"

        /**
         * Default max context length (in tokens).
         * LiteRT-LM `maxNumTokens` controls the KV-cache size, i.e. how many tokens
         * (input + output) the engine can hold in a single session.
         *
         * Typical values:
         *   - 4096  : low memory devices (~2 GB model + ~0.5 GB KV)
         *   - 8192  : default, good balance (most Gemma models)
         *   - 16384 : for longer conversations (needs ~1 GB more RAM)
         *   - 32768 : maximum for Gemma-4-E2B (needs ~2 GB+ extra RAM)
         */
        const val DEFAULT_MAX_TOKENS = 8192
    }

    private val gson = Gson()

    // ── Engine state (process-private) ──────────────────────────────
    private val engineLock = ReentrantLock()
    private var engine: Engine? = null
    private var loadedModelPath: String? = null
    private var backendLabel: String = "none"

    // ── Conversation state (single-session, guarded by engineLock) ──
    private var conversation: Conversation? = null
    private var conversationSystemPrompt: String? = null
    private var conversationMessageCount = 0

    // ── Status ──────────────────────────────────────────────────────
    enum class Status { IDLE, LOADING, READY, ERROR }

    private val statusRef = AtomicReference(Status.IDLE)
    @Volatile var lastError: String? = null
        private set

    val status: Status get() = statusRef.get()

    // ════════════════════════════════════════════════════════════════
    //  Engine management
    // ════════════════════════════════════════════════════════════════

    /**
     * Load a model from disk. Safe to call multiple times — skips if same model is already loaded.
     * This blocks for 2-5 s; call from a background thread.
     */
    fun loadModel(modelPath: String, preferCpu: Boolean = false): Boolean {
        engineLock.withLock {
            if (engine != null && loadedModelPath == modelPath) {
                XLog.i(TAG, "loadModel: already loaded $modelPath ($backendLabel)")
                statusRef.set(Status.READY)
                return true
            }
            statusRef.set(Status.LOADING)
            closeEngineLocked()

            val backend: Backend = if (preferCpu) Backend.CPU() else Backend.GPU()
            return try {
                val newEngine = createEngine(modelPath, backend)
                engine = newEngine
                loadedModelPath = modelPath
                backendLabel = if (backend is Backend.CPU) "CPU" else "GPU"
                statusRef.set(Status.READY)
                lastError = null
                XLog.i(TAG, "loadModel: ready ($backendLabel) $modelPath")
                true
            } catch (gpuErr: Exception) {
                if (backend is Backend.GPU && isGpuFailure(gpuErr)) {
                    XLog.w(TAG, "loadModel: GPU failed, falling back to CPU: ${gpuErr.message}")
                    try {
                        val cpuEngine = createEngine(modelPath, Backend.CPU())
                        engine = cpuEngine
                        loadedModelPath = modelPath
                        backendLabel = "CPU"
                        statusRef.set(Status.READY)
                        lastError = null
                        XLog.i(TAG, "loadModel: ready (CPU fallback) $modelPath")
                        true
                    } catch (cpuErr: Exception) {
                        handleLoadError(cpuErr)
                        false
                    }
                } else {
                    handleLoadError(gpuErr)
                    false
                }
            }
        }
    }

    /**
     * Unload the current model and release all native resources.
     */
    fun unloadModel() {
        engineLock.withLock {
            closeEngineLocked()
            statusRef.set(Status.IDLE)
            XLog.i(TAG, "unloadModel: done")
        }
    }

    private fun createEngine(modelPath: String, backend: Backend): Engine {
        val config = EngineConfig(
            modelPath = modelPath,
            backend = backend,
            maxNumTokens = maxContextLength,
            cacheDir = context.cacheDir.path
        )
        XLog.i(TAG, "createEngine: maxNumTokens=$maxContextLength")
        return Engine(config).also { it.initialize() }
    }

    private fun handleLoadError(e: Exception) {
        lastError = e.message
        statusRef.set(Status.ERROR)
        XLog.e(TAG, "loadModel failed", e)
    }

    private fun closeEngineLocked() {
        try { conversation?.close() } catch (_: Exception) {}
        conversation = null
        conversationSystemPrompt = null
        conversationMessageCount = 0
        try { engine?.close() } catch (_: Exception) {}
        engine = null
        loadedModelPath = null
        backendLabel = "none"
    }

    // ════════════════════════════════════════════════════════════════
    //  NanoHTTPD routing
    // ════════════════════════════════════════════════════════════════

    override fun serve(session: IHTTPSession): Response {
        if (session.method == Method.OPTIONS) {
            return cors(newFixedLengthResponse(Response.Status.OK, MIME_PLAINTEXT, ""))
        }

        val uri = session.uri
        val method = session.method

        return try {
            when {
                uri == "/v1/chat/completions" && method == Method.POST -> handleChatCompletions(session)
                uri == "/v1/models" && method == Method.GET -> handleListModels()
                uri == "/health" && method == Method.GET -> handleHealth()
                else -> cors(jsonError(Response.Status.NOT_FOUND, "not found"))
            }
        } catch (e: Exception) {
            XLog.e(TAG, "serve error: ${e.message}", e)
            cors(jsonError(Response.Status.INTERNAL_ERROR, e.message ?: "internal error"))
        }
    }

    // ── POST /v1/chat/completions ───────────────────────────────────

    private fun handleChatCompletions(session: IHTTPSession): Response {
        if (statusRef.get() != Status.READY) {
            return cors(jsonError(Response.Status.SERVICE_UNAVAILABLE,
                "Model not loaded. Status: ${statusRef.get()}, error: ${lastError ?: "none"}"))
        }

        val body = readBody(session)
        val json = JsonParser.parseString(body).asJsonObject

        val messages = json.getAsJsonArray("messages")
        val stream = json.get("stream")?.asBoolean ?: false
        val temperature = json.get("temperature")?.asDouble ?: 0.7
        val modelId = json.get("model")?.asString ?: loadedModelPath?.substringAfterLast("/") ?: "local"

        return engineLock.withLock {
            val eng = engine ?: return cors(jsonError(Response.Status.SERVICE_UNAVAILABLE, "Engine not available"))

            // Rebuild conversation if system prompt changed or too many turns
            val systemPrompt = extractSystemPrompt(messages)
            if (conversation == null
                || conversationSystemPrompt != systemPrompt
                || conversationMessageCount >= 8
            ) {
                try { conversation?.close() } catch (_: Exception) {}
                conversation = eng.createConversation(ConversationConfig(
                    systemInstruction = Contents.of(systemPrompt),
                    samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = temperature)
                ))
                conversationSystemPrompt = systemPrompt
                conversationMessageCount = 0
            }

            val conv = conversation!!
            val lastUserContent = extractLastUserContent(messages)

            if (stream) {
                handleStreamingResponse(conv, lastUserContent, modelId)
            } else {
                handleBlockingResponse(conv, lastUserContent, modelId)
            }
        }
    }

    private fun handleBlockingResponse(conv: Conversation, prompt: String, modelId: String): Response {
        val rawText = try {
            val resp = conv.sendMessage(prompt)
            conversationMessageCount++
            resp.contents?.toString()?.trim() ?: ""
        } catch (e: Exception) {
            val errorMsg = e.message ?: ""
            if (errorMsg.contains("Failed to parse tool calls")) {
                conversationMessageCount++
                errorMsg.substringAfter("from response: ").substringBefore("code block:").trim()
            } else {
                throw e
            }
        }

        val toolCalls = extractToolCalls(rawText)
        val id = "chatcmpl-${UUID.randomUUID().toString().take(12)}"

        val choice = JsonObject().apply {
            addProperty("index", 0)
            add("message", buildAssistantMessage(rawText, toolCalls))
            addProperty("finish_reason", if (toolCalls.size() > 0) "tool_calls" else "stop")
        }

        val result = JsonObject().apply {
            addProperty("id", id)
            addProperty("object", "chat.completion")
            addProperty("model", modelId)
            addProperty("created", System.currentTimeMillis() / 1000)
            add("choices", JsonArray().apply { add(choice) })
            add("usage", JsonObject().apply {
                addProperty("prompt_tokens", 0)
                addProperty("completion_tokens", 0)
                addProperty("total_tokens", 0)
            })
        }

        return cors(newFixedLengthResponse(Response.Status.OK, MIME_JSON, result.toString()))
    }

    private fun handleStreamingResponse(conv: Conversation, prompt: String, modelId: String): Response {
        val rawText = try {
            val resp = conv.sendMessage(prompt)
            conversationMessageCount++
            resp.contents?.toString()?.trim() ?: ""
        } catch (e: Exception) {
            val errorMsg = e.message ?: ""
            if (errorMsg.contains("Failed to parse tool calls")) {
                conversationMessageCount++
                errorMsg.substringAfter("from response: ").substringBefore("code block:").trim()
            } else {
                throw e
            }
        }

        val id = "chatcmpl-${UUID.randomUUID().toString().take(12)}"
        val toolCalls = extractToolCalls(rawText)
        val sb = StringBuilder()

        if (toolCalls.size() > 0) {
            // Send tool calls as a single SSE event
            val delta = JsonObject().apply {
                addProperty("role", "assistant")
                add("tool_calls", toolCalls)
            }
            val chunk = buildSseChunk(id, modelId, delta, "tool_calls")
            sb.append("data: ").append(chunk).append("\n\n")
        } else {
            // Stream text in ~20-char chunks to simulate token-level streaming
            val cleanText = rawText
            val chunkSize = 20
            for (i in cleanText.indices step chunkSize) {
                val part = cleanText.substring(i, minOf(i + chunkSize, cleanText.length))
                val delta = JsonObject().apply { addProperty("content", part) }
                val chunk = buildSseChunk(id, modelId, delta, null)
                sb.append("data: ").append(chunk).append("\n\n")
            }
            // Final chunk with finish_reason
            val finalDelta = JsonObject()
            val finalChunk = buildSseChunk(id, modelId, finalDelta, "stop")
            sb.append("data: ").append(finalChunk).append("\n\n")
        }

        sb.append("data: [DONE]\n\n")

        val bytes = sb.toString().toByteArray(Charsets.UTF_8)
        val resp = newFixedLengthResponse(Response.Status.OK, MIME_SSE, ByteArrayInputStream(bytes), bytes.size.toLong())
        resp.addHeader("Cache-Control", "no-cache")
        resp.addHeader("Connection", "keep-alive")
        return cors(resp)
    }

    private fun buildSseChunk(id: String, model: String, delta: JsonObject, finishReason: String?): String {
        val choice = JsonObject().apply {
            addProperty("index", 0)
            add("delta", delta)
            if (finishReason != null) addProperty("finish_reason", finishReason)
        }
        return JsonObject().apply {
            addProperty("id", id)
            addProperty("object", "chat.completion.chunk")
            addProperty("model", model)
            addProperty("created", System.currentTimeMillis() / 1000)
            add("choices", JsonArray().apply { add(choice) })
        }.toString()
    }

    // ── GET /v1/models ──────────────────────────────────────────────

    private fun handleListModels(): Response {
        val data = JsonArray()

        // Add loaded model
        loadedModelPath?.let { path ->
            val modelId = LocalModelManager.AVAILABLE_MODELS
                .find { path.endsWith(it.fileName) }?.id
                ?: path.substringAfterLast("/").removeSuffix(".litertlm")
            data.add(JsonObject().apply {
                addProperty("id", modelId)
                addProperty("object", "model")
                addProperty("created", System.currentTimeMillis() / 1000)
                addProperty("owned_by", "local-litertlm")
            })
        }

        // Add known available models on device
        LocalModelManager.AVAILABLE_MODELS.forEach { model ->
            val isLoaded = loadedModelPath?.endsWith(model.fileName) == true
            if (!isLoaded) {
                val downloaded = LocalModelManager.isModelDownloaded(context, model)
                if (downloaded) {
                    data.add(JsonObject().apply {
                        addProperty("id", model.id)
                        addProperty("object", "model")
                        addProperty("created", System.currentTimeMillis() / 1000)
                        addProperty("owned_by", "local-litertlm")
                    })
                }
            }
        }

        val result = JsonObject().apply {
            addProperty("object", "list")
            add("data", data)
        }
        return cors(newFixedLengthResponse(Response.Status.OK, MIME_JSON, result.toString()))
    }

    // ── GET /health ─────────────────────────────────────────────────

    private fun handleHealth(): Response {
        val result = JsonObject().apply {
            addProperty("status", statusRef.get().name.lowercase())
            addProperty("model", loadedModelPath?.substringAfterLast("/") ?: "none")
            addProperty("backend", backendLabel)
            addProperty("max_context_length", maxContextLength)
            lastError?.let { addProperty("error", it) }
        }
        return cors(newFixedLengthResponse(Response.Status.OK, MIME_JSON, result.toString()))
    }

    // ════════════════════════════════════════════════════════════════
    //  Tool-call extraction (Gemma 4 multi-format parser)
    // ════════════════════════════════════════════════════════════════

    /**
     * Parse Gemma 4's diverse tool call output formats into OpenAI-compatible JSON.
     * Returns a JsonArray of tool_calls (may be empty).
     */
    private fun extractToolCalls(text: String): JsonArray {
        val calls = JsonArray()

        // Pattern 1: <tool_call>{"name":...,"arguments":{...}}</tool_call>
        TOOL_CALL_PATTERN.findAll(text).forEach { match ->
            val content = match.groupValues[1].trim()
            parseToolCallToJson(content)?.let { calls.add(it) }
        }
        if (calls.size() > 0) return calls

        // Pattern 2: Gemma 4 native <|tool_call>call:name{key:<|"|>value<|"|>}<tool_call|>
        GEMMA4_NATIVE_PATTERN.findAll(text).forEach { match ->
            parseGemma4NativeToJson(match.groupValues[1])?.let { calls.add(it) }
        }
        if (calls.size() > 0) return calls

        // Pattern 2b: Gemma 4 native without closing tag
        GEMMA4_NO_CLOSE_PATTERN.findAll(text).forEach { match ->
            parseGemma4NativeToJson(match.groupValues[1].trim())?.let { calls.add(it) }
        }
        if (calls.size() > 0) return calls

        // Pattern 3: ```tool_call\n...\n```
        TOOL_CALL_BLOCK_PATTERN.findAll(text).forEach { match ->
            parseToolCallToJson(match.groupValues[1])?.let { calls.add(it) }
        }
        if (calls.size() > 0) return calls

        // Pattern 4: functioncall: {...}
        FUNCTION_CALL_PATTERN.findAll(text).forEach { match ->
            parseToolCallToJson(match.groupValues[1], argsKey = "args")?.let { calls.add(it) }
        }

        return calls
    }

    private fun parseToolCallToJson(json: String, argsKey: String = "arguments"): JsonObject? {
        return try {
            var fixed = json.trim()
            // Auto-close missing braces
            val open = fixed.count { it == '{' }
            val close = fixed.count { it == '}' }
            repeat(open - close) { fixed += "}" }

            val map = JsonParser.parseString(fixed).asJsonObject
            val name = map.get("name")?.asString ?: return null
            val args = map.get(argsKey) ?: JsonObject()

            JsonObject().apply {
                addProperty("id", "call_${UUID.randomUUID().toString().take(8)}")
                addProperty("type", "function")
                add("function", JsonObject().apply {
                    addProperty("name", name)
                    addProperty("arguments", if (args.isJsonObject) args.toString() else args.asString)
                })
            }
        } catch (e: Exception) {
            XLog.w(TAG, "parseToolCallToJson failed: $json", e)
            null
        }
    }

    private fun parseGemma4NativeToJson(rawContent: String): JsonObject? {
        return try {
            val content = rawContent.trim()
            val nameMatch = Regex("""^call:(\w+)[\(\{]""").find(content) ?: return parseToolCallToJson(content)
            val name = nameMatch.groupValues[1]

            val openChar = content[nameMatch.range.last]
            val closeChar = if (openChar == '{') '}' else ')'
            val paramsStart = content.indexOf(openChar)
            val paramsEnd = content.lastIndexOf(closeChar)
            if (paramsStart < 0 || paramsEnd <= paramsStart) return null
            val paramsRaw = content.substring(paramsStart + 1, paramsEnd)

            val argsMap = JsonObject()

            // Parse Gemma native key-value pairs
            Regex("""(\w+):<\|"\|>(.*?)<\|"\|>""").findAll(paramsRaw).forEach { kv ->
                argsMap.addProperty(kv.groupValues[1], kv.groupValues[2])
            }
            Regex("""(\w+)[=:]"([^"]*?)"""").findAll(paramsRaw).forEach { kv ->
                if (!argsMap.has(kv.groupValues[1])) {
                    argsMap.addProperty(kv.groupValues[1], kv.groupValues[2])
                }
            }
            Regex("""(\w+):([^,<}"=\s]+)""").findAll(paramsRaw).forEach { kv ->
                if (!argsMap.has(kv.groupValues[1])) {
                    argsMap.addProperty(kv.groupValues[1], kv.groupValues[2])
                }
            }

            JsonObject().apply {
                addProperty("id", "call_${UUID.randomUUID().toString().take(8)}")
                addProperty("type", "function")
                add("function", JsonObject().apply {
                    addProperty("name", name)
                    addProperty("arguments", argsMap.toString())
                })
            }
        } catch (e: Exception) {
            XLog.w(TAG, "parseGemma4NativeToJson failed: $rawContent", e)
            null
        }
    }

    // ════════════════════════════════════════════════════════════════
    //  Helpers
    // ════════════════════════════════════════════════════════════════

    private fun extractSystemPrompt(messages: JsonArray): String {
        for (msg in messages) {
            val obj = msg.asJsonObject
            if (obj.get("role")?.asString == "system") {
                return obj.get("content")?.asString ?: ""
            }
        }
        return ""
    }

    private fun extractLastUserContent(messages: JsonArray): String {
        // Walk backwards to find the last user/tool message
        for (i in messages.size() - 1 downTo 0) {
            val msg = messages[i].asJsonObject
            val role = msg.get("role")?.asString ?: continue
            when (role) {
                "user" -> return msg.get("content")?.asString ?: ""
                "tool" -> {
                    val toolName = msg.get("name")?.asString ?: "tool"
                    val content = msg.get("content")?.asString ?: ""
                    return "[Tool $toolName result]: ${content.take(400)}"
                }
            }
        }
        return ""
    }

    private fun buildAssistantMessage(rawText: String, toolCalls: JsonArray): JsonObject {
        return JsonObject().apply {
            addProperty("role", "assistant")
            if (toolCalls.size() > 0) {
                // Strip tool call markup from text
                val cleanText = rawText
                    .replace(TOOL_CALL_PATTERN, "")
                    .replace(GEMMA4_NATIVE_PATTERN, "")
                    .replace(TOOL_CALL_BLOCK_PATTERN, "")
                    .replace(FUNCTION_CALL_PATTERN, "")
                    .trim()
                if (cleanText.isNotEmpty()) addProperty("content", cleanText)
                else add("content", null as? String?)
                add("tool_calls", toolCalls)
            } else {
                addProperty("content", rawText)
            }
        }
    }

    private fun readBody(session: IHTTPSession): String {
        val files = mutableMapOf<String, String>()
        session.parseBody(files)
        return files["postData"] ?: ""
    }

    private fun jsonError(status: Response.Status, message: String): Response {
        val body = JsonObject().apply {
            add("error", JsonObject().apply {
                addProperty("message", message)
                addProperty("type", "server_error")
            })
        }
        return newFixedLengthResponse(status, MIME_JSON, body.toString())
    }

    private fun cors(response: Response): Response {
        response.addHeader("Access-Control-Allow-Origin", "*")
        response.addHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        response.addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization")
        return response
    }

    private fun isGpuFailure(error: Throwable?): Boolean {
        val msg = error?.message.orEmpty()
        return msg.contains("OpenCL", ignoreCase = true)
                || msg.contains("GPU", ignoreCase = true)
                || msg.contains("Failed to create engine", ignoreCase = true)
                || msg.contains("compiled model", ignoreCase = true)
    }

    // Regex patterns (mirror of LocalLlmClient patterns)
    private val TOOL_CALL_PATTERN = Regex("""<tool_call>(.*?)</tool_call>""", RegexOption.DOT_MATCHES_ALL)
    private val GEMMA4_NATIVE_PATTERN = Regex("""<\|tool_call>(.*?)<tool_call\|>""", RegexOption.DOT_MATCHES_ALL)
    private val GEMMA4_NO_CLOSE_PATTERN = Regex("""<\|tool_call>(call:\w+[\(\{].*)""")
    private val TOOL_CALL_BLOCK_PATTERN = Regex("""```tool_call\s*\n(.*?)\n\s*```""", RegexOption.DOT_MATCHES_ALL)
    private val FUNCTION_CALL_PATTERN = Regex("""(?:functioncall|function_call|tool_call)\s*:\s*(\{.*?\})""", RegexOption.DOT_MATCHES_ALL)
}
