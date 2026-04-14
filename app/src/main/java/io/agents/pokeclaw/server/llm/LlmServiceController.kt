// Copyright 2026 PokeClaw (agents.io). All rights reserved.
// Licensed under the Apache License, Version 2.0.

package io.agents.pokeclaw.server.llm

import android.content.Context
import android.content.Intent
import android.os.Build
import com.google.gson.JsonParser
import io.agents.pokeclaw.utils.XLog
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.util.concurrent.TimeUnit

/**
 * Main-process controller for the `:llm` process LLM service.
 *
 * Provides a simple API to start/stop the background LLM HTTP server
 * and check its health — all without touching any existing LLM code.
 *
 * Usage:
 *   // Start the local LLM service (auto-detects best model)
 *   LlmServiceController.start(context)
 *
 *   // Start with explicit model path
 *   LlmServiceController.start(context, modelPath = "/path/to/model.litertlm")
 *
 *   // Check health
 *   val health = LlmServiceController.health()  // nullable HealthInfo
 *
 *   // Stop
 *   LlmServiceController.stop(context)
 *
 * Once the service is running, any OpenAI-compatible client can connect to:
 *   http://127.0.0.1:8086/v1/chat/completions
 */
object LlmServiceController {

    private const val TAG = "LlmServiceController"
    const val BASE_URL = "http://127.0.0.1:${LocalLlmServer.DEFAULT_PORT}"
    const val CHAT_COMPLETIONS_URL = "$BASE_URL/v1/chat/completions"
    const val MODELS_URL = "$BASE_URL/v1/models"
    const val HEALTH_URL = "$BASE_URL/health"

    data class HealthInfo(
        val status: String,
        val model: String,
        val backend: String,
        val maxContextLength: Int = 0,
        val error: String? = null,
    ) {
        val isReady: Boolean get() = status == "ready"
    }

    private val httpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(2, TimeUnit.SECONDS)
            .readTimeout(3, TimeUnit.SECONDS)
            .build()
    }

    /**
     * Start the LLM service in `:llm` process as a foreground service.
     *
     * @param modelPath Explicit model file path, or null to auto-detect
     * @param preferCpu Force CPU backend (skip GPU attempt)
     * @param maxContextLength KV-cache size in tokens (input + output).
     *        Larger values allow longer conversations but consume more RAM.
     *        Typical values: 4096 (low-RAM), 8192 (default), 16384, 32768 (max for Gemma-4).
     */
    fun start(
        context: Context,
        modelPath: String? = null,
        preferCpu: Boolean = false,
        maxContextLength: Int = LocalLlmServer.DEFAULT_MAX_TOKENS,
    ) {
        val intent = LlmProcessService.startIntent(context, modelPath, preferCpu, maxContextLength)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
            XLog.i(TAG, "start: LlmProcessService start requested")
        } catch (e: Exception) {
            XLog.e(TAG, "start: failed to start service", e)
        }
    }

    /**
     * Stop the LLM service. Unloads the model and stops the HTTP server.
     */
    fun stop(context: Context) {
        try {
            context.stopService(Intent(context, LlmProcessService::class.java))
            XLog.i(TAG, "stop: LlmProcessService stop requested")
        } catch (e: Exception) {
            XLog.e(TAG, "stop: failed", e)
        }
    }

    /**
     * Quick health check — returns null if the service is unreachable.
     * Must be called from a background thread.
     */
    fun health(): HealthInfo? {
        return try {
            val request = Request.Builder().url(HEALTH_URL).get().build()
            val response = httpClient.newCall(request).execute()
            if (!response.isSuccessful) return null
            val body = response.body?.string() ?: return null
            val json = JsonParser.parseString(body).asJsonObject
            HealthInfo(
                status = json.get("status")?.asString ?: "unknown",
                model = json.get("model")?.asString ?: "none",
                backend = json.get("backend")?.asString ?: "none",
                maxContextLength = json.get("max_context_length")?.asInt ?: 0,
                error = json.get("error")?.asString
            )
        } catch (e: Exception) {
            null
        }
    }

    /**
     * Check if the service is reachable and the model is loaded.
     * Must be called from a background thread.
     */
    fun isReady(): Boolean {
        return health()?.isReady == true
    }

    /**
     * Quick test: send a simple chat completion request.
     * Returns the assistant reply text, or null on error.
     * Must be called from a background thread.
     */
    fun quickTest(prompt: String = "Hello, who are you?"): String? {
        return try {
            val json = """
                {
                    "model": "local",
                    "messages": [
                        {"role": "user", "content": ${com.google.gson.Gson().toJson(prompt)}}
                    ],
                    "stream": false
                }
            """.trimIndent()

            val request = Request.Builder()
                .url(CHAT_COMPLETIONS_URL)
                .post(json.toRequestBody("application/json".toMediaType()))
                .build()

            val response = httpClient.newBuilder()
                .readTimeout(120, TimeUnit.SECONDS)
                .build()
                .newCall(request)
                .execute()

            if (!response.isSuccessful) {
                XLog.e(TAG, "quickTest: HTTP ${response.code}")
                return null
            }

            val body = response.body?.string() ?: return null
            val respJson = JsonParser.parseString(body).asJsonObject
            respJson.getAsJsonArray("choices")
                ?.get(0)?.asJsonObject
                ?.getAsJsonObject("message")
                ?.get("content")?.asString
        } catch (e: Exception) {
            XLog.e(TAG, "quickTest failed", e)
            null
        }
    }
}
