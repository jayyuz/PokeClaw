# PokeClaw 本地模型运行架构分析

> 本文档详细分析 PokeClaw 项目中 **On-Device LLM（本地大模型）** 推理的完整实现，涵盖引擎管理、推理桥接、工具调用解析、模型下载、配置管理等各层架构。

---

## 目录

- [1. 技术栈总览](#1-技术栈总览)
- [2. 架构分层](#2-架构分层)
- [3. 第一层：EngineHolder — 进程级引擎单例](#3-第一层engineholder--进程级引擎单例)
- [4. 第二层：LocalModelRuntime — 运行时管理与故障恢复](#4-第二层localmodelruntime--运行时管理与故障恢复)
- [5. 第三层：LocalLlmClient — 推理桥接与工具调用解析](#5-第三层localllmclient--推理桥接与工具调用解析)
- [6. 第四层：LocalModelManager — 模型下载与存储管理](#6-第四层localmodelmanager--模型下载与存储管理)
- [7. 第五层：ModelConfigRepository — LOCAL/CLOUD 配置管理](#7-第五层modelconfigrepository--localcloud-配置管理)
- [8. 第六层：LlmSessionManager — 会话便捷方法](#8-第六层llmsessionmanager--会话便捷方法)
- [9. 辅助类](#9-辅助类)
- [10. 完整推理链路追踪](#10-完整推理链路追踪)
- [11. 三级 GPU→CPU 回退机制](#11-三级-gpucpu-回退机制)
- [12. 四格式工具调用解析器](#12-四格式工具调用解析器)
- [13. 设计亮点总结](#13-设计亮点总结)
- [14. 文件清单](#14-文件清单)

---

## 1. 技术栈总览

| 组件 | 技术选型 | 版本/规格 |
|------|---------|-----------|
| 推理框架 | Google LiteRT-LM SDK | `com.google.ai.edge.litertlm:litertlm-android:0.10.0` |
| 模型 | Gemma 4 E2B / E4B | 2.6 GB / 3.6 GB（`.litertlm` 格式） |
| 模型来源 | HuggingFace | `litert-community/gemma-4-*-it-litert-lm` |
| Agent 框架 | LangChain4j | 1.12.2 |
| 构建目标 | Android | minSdk 28, targetSdk 36, compileSdk 36 |
| 持久化 | MMKV | 本地配置存储 |

---

## 2. 架构分层

```
┌─────────────────────────────────────────────────────────────┐
│                     DefaultAgentService                     │  ← Agent Loop
│                   (Agent 循环，工具执行)                       │
├─────────────────────────────────────────────────────────────┤
│  Layer 6: LlmSessionManager        便捷方法 (singleShot)    │
├─────────────────────────────────────────────────────────────┤
│  Layer 5: ModelConfigRepository     LOCAL/CLOUD 配置管理     │
├─────────────────────────────────────────────────────────────┤
│  Layer 4: LocalModelManager         模型下载与存储管理        │
├─────────────────────────────────────────────────────────────┤
│  Layer 3: LocalLlmClient            推理桥接 + 工具调用解析   │
├─────────────────────────────────────────────────────────────┤
│  Layer 2: LocalModelRuntime         运行时管理 + GPU→CPU 回退 │
├─────────────────────────────────────────────────────────────┤
│  Layer 1: EngineHolder              进程级引擎单例            │
├─────────────────────────────────────────────────────────────┤
│            Google LiteRT-LM SDK (Native)                    │  ← 底层推理引擎
└─────────────────────────────────────────────────────────────┘
```

所有源文件位于：`app/src/main/java/io/agents/pokeclaw/agent/llm/`

---

## 3. 第一层：EngineHolder — 进程级引擎单例

**文件**: `EngineHolder.kt` (111 行)

### 设计动机

Engine 初始化在 CPU 后端耗时 **2-3 秒**。如果没有进程级单例，Chat UI 关闭引擎 → Task Agent 创建新引擎 → 任务完成后 Chat 再次加载引擎，每次往返浪费 **4-6 秒**。

### 核心实现

```kotlin
object EngineHolder {
    private var engine: Engine? = null
    private var currentModelPath: String? = null
    private var currentBackendLabel: String? = null

    @Synchronized
    fun getOrCreate(modelPath: String, cacheDir: String, backend: Backend = Backend.CPU()): Engine {
        val existing = engine
        if (existing != null && currentModelPath == modelPath) {
            return existing  // 复用现有引擎
        }
        // 模型路径变更 → 关闭旧引擎，创建新引擎
        existing?.close()
        val engineConfig = EngineConfig(
            modelPath = modelPath,
            backend = backend,
            maxNumTokens = 8192,
            cacheDir = cacheDir
        )
        val newEngine = Engine(engineConfig).also { it.initialize() }
        engine = newEngine
        currentModelPath = modelPath
        return newEngine
    }

    @Synchronized
    fun close() { ... }  // 仅在用户删除模型时调用

    fun isReady(modelPath: String): Boolean
    fun getBackendLabel(modelPath: String?): String?
}
```

### 关键设计

| 特性 | 说明 |
|------|------|
| **@Synchronized** | Chat 执行器线程和 Task 执行器线程均可安全调用 |
| **modelPath 匹配复用** | 相同模型路径直接返回缓存引擎 |
| **maxNumTokens = 8192** | 上下文窗口大小 |
| **close() 仅用于卸载** | 正常 Chat/Task 切换 **不** 调用 close，只关闭 Conversation |

---

## 4. 第二层：LocalModelRuntime — 运行时管理与故障恢复

**文件**: `LocalModelRuntime.kt` (186 行)

### 核心方法

#### 4.1 `acquireSharedEngine()` — 获取引擎 + GPU→CPU 自动回退

```kotlin
fun acquireSharedEngine(context: Context, modelPath: String, preferCpu: Boolean = false): LocalEngineLease {
    val shouldUseCpu = preferCpu || KVUtils.getLocalBackendPreference().equals("CPU", ignoreCase = true)
    if (shouldUseCpu) {
        return LocalEngineLease(EngineHolder.getOrCreate(modelPath, cacheDir, Backend.CPU()), "CPU")
    }
    return try {
        LocalEngineLease(EngineHolder.getOrCreate(modelPath, cacheDir, Backend.GPU()), "GPU")
    } catch (e: Exception) {
        if (!isGpuBackendFailure(e)) throw e
        forceCpuEngine(context, modelPath)  // GPU 失败 → 回退 CPU
    }
}
```

#### 4.2 `openConversation()` — 5 次重试 + 渐进式恢复

```kotlin
fun openConversation(context, modelPath, conversationConfig, preferCpu, maxRetries = 5): LocalConversationLease {
    for (attempt in 1..maxRetries) {
        try {
            val engineLease = acquireSharedEngine(context, modelPath, preferCpu = forceCpu)
            val conversation = engineLease.engine.createConversation(conversationConfig)
            return LocalConversationLease(engine, conversation, backendLabel)
        } catch (e: Exception) {
            if (isSessionConflict(e)) throw ...  // 单会话限制，不重试
            if (!forceCpu && isGpuBackendFailure(e)) {
                forceCpuEngine(context, modelPath)  // attempt 1-2: GPU→CPU
                forceCpu = true
            } else if (attempt == 3) {
                resetSharedEngine()  // attempt 3: 完全重置引擎
            }
            Thread.sleep(1500)
        }
    }
}
```

#### 4.3 `runSingleShot()` — 快速单次推理

用于 `TaskClassifier` 等需要快速单次推理的场景：

```kotlin
fun runSingleShot(context, modelPath, systemPrompt, prompt, temperature = 0.3): LocalSingleShotResult {
    val lease = openConversation(context, modelPath, ConversationConfig(
        systemInstruction = Contents.of(systemPrompt),
        samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = temperature)
    ))
    return try {
        val response = lease.conversation.sendMessage(prompt, emptyMap())
        LocalSingleShotResult(text = response.contents?.toString()?.trim(), backendLabel)
    } finally {
        lease.conversation.close()
    }
}
```

#### 4.4 GPU 故障检测

```kotlin
fun isGpuBackendFailure(error: Throwable?): Boolean {
    val message = error?.message.orEmpty()
    return message.contains("OpenCL", ignoreCase = true) ||
        message.contains("GPU", ignoreCase = true) ||
        message.contains("nativeSendMessage", ignoreCase = true) ||
        message.contains("Failed to create engine", ignoreCase = true) ||
        message.contains("compiled model", ignoreCase = true)
}
```

通过**错误消息关键词匹配**检测 GPU 后端故障，包括 OpenCL 库缺失、GPU 初始化失败、native 调用崩溃等。

---

## 5. 第三层：LocalLlmClient — 推理桥接与工具调用解析

**文件**: `LocalLlmClient.kt` (616 行) — **最核心的文件**

### 5.1 Stateless ↔ Stateful 桥接

**核心挑战**: LangChain4j 的 `chat()` 接口是 **无状态** 的（每次传入完整 `List<ChatMessage>`），而 LiteRT-LM 的 `Conversation.sendMessage()` 是 **有状态** 的（增量发送消息）。

**解决方案**: 使用 `processedMessageCount` 追踪已处理消息数，只发送增量部分：

```kotlin
class LocalLlmClient(private val config: AgentConfig) : LlmClient {
    private var conversation: Conversation? = null
    private var processedMessageCount = 0
    private var sendCount = 0

    override fun chat(messages: List<ChatMessage>, toolSpecs: List<ToolSpecification>): LlmResponse {
        // 检测新任务或需要重建对话
        if (processedMessageCount == 0 || messages.size < processedMessageCount || sendCount >= 8) {
            createConversation(systemPrompt, toolSpecs)  // 重建对话
            sendCount = 0
            processedMessageCount = 0
        }
        // 只发送增量消息
        val newMessages = messages.subList(processedMessageCount.coerceAtMost(messages.size), messages.size)
        for (msg in newMessages) {
            when (msg) {
                is UserMessage -> lastResponse = conversation.sendMessage(msg.singleText())
                is ToolExecutionResultMessage -> {
                    val truncated = msg.text().take(400)  // 截断工具结果
                    lastResponse = conversation.sendMessage("[Tool ${msg.toolName()} result]: $truncated")
                }
            }
        }
        processedMessageCount = messages.size
        return parseResponse(lastResponse)
    }
}
```

### 5.2 对话回收机制

**每 8 次 `sendMessage` 调用后，强制重建对话**，防止上下文漂移：

```kotlin
if (sendCount >= 8) {
    createConversation(systemPrompt, toolSpecs)
    sendCount = 0
    processedMessageCount = 0
}
```

### 5.3 工具声明转换

将 LangChain4j 的 `ToolSpecification` 转换为 LiteRT-LM 的 `OpenApiTool`：

```kotlin
private fun createConversation(systemPrompt: String, toolSpecs: List<ToolSpecification>) {
    val nativeTools = toolSpecs.mapNotNull { spec ->
        tool(object : OpenApiTool {
            override fun getToolDescriptionJsonString(): String = Gson().toJson(mapOf(
                "name" to spec.name(),
                "description" to (spec.description() ?: ""),
                "parameters" to ...
            ))
            override fun execute(params: String): String = "{}" // 不自动执行
        })
    }
    val convConfig = ConversationConfig(
        systemInstruction = Contents.of(systemPrompt),
        tools = nativeTools,
        automaticToolCalling = false  // ← 关键：工具执行由 DefaultAgentService 的 Agent Loop 处理
    )
    val lease = LocalModelRuntime.openConversation(...)
    conversation = lease.conversation
}
```

### 5.4 SDK 错误恢复

当 LiteRT-LM SDK 无法解析模型输出的工具调用时，从异常消息中提取原始模型输出并自行解析：

```kotlin
try {
    lastResponse = conv.sendMessage(msg.singleText())
} catch (e: Exception) {
    val errorMsg = e.message ?: ""
    if (errorMsg.contains("Failed to parse tool calls") && errorMsg.contains("tool_call")) {
        // 从错误消息中提取原始输出
        val rawOutput = errorMsg.substringAfter("from response: ").substringBefore("code block:")
        lastResponse = rawOutput.trim()  // 交给自定义解析器处理
    } else {
        throw e
    }
}
```

### 5.5 工具结果截断

防止本地模型 token 溢出：

```kotlin
is ToolExecutionResultMessage -> {
    val truncatedResult = msg.text().take(400)  // 截断到 400 字符
    val toolResultText = "[Tool ${msg.toolName()} result]: $truncatedResult"
    lastResponse = conv.sendMessage(toolResultText)
}
```

### 5.6 内置系统提示词

```kotlin
private const val LOCAL_SYSTEM_PROMPT = """You control an Android phone via tools. Screen shows elements as:
[n1] "text" [flags] (x,y) where n1 is the node ID and (x,y) is the tap target.

Rules:
- Use open_app(app_name) to open apps
- Use tap_node(node_id) to tap elements by node ID (preferred)
- Use tap(x,y) only when no node ID is available
- Use input_text(text) to type into focused editable fields
- Use system_key(key) with key="back","home","enter" for navigation
- Use finish(summary) when task is complete
- One tool per turn. Read screen after each action.
- To message someone: use send_message(contact="Name", message="text", app="WhatsApp")
- Do NOT try to navigate messaging apps manually — always use send_message tool instead."""
```

### 5.7 GPU→CPU 推理级回退

在 `chat()` 方法中捕获 GPU 推理异常，回退到 CPU 后重试：

```kotlin
override fun chat(messages: List<ChatMessage>, toolSpecs: List<ToolSpecification>): LlmResponse {
    return try {
        chatInternal(messages, toolSpecs)
    } catch (e: Exception) {
        if (!gpuFailed && LocalModelRuntime.isGpuBackendFailure(e)) {
            fallbackToCpu()
            chatInternal(messages, toolSpecs)  // CPU 重试
        } else throw e
    }
}
```

---

## 6. 第四层：LocalModelManager — 模型��载与存储管理

**文件**: `LocalModelManager.kt` (437 行)

### 6.1 模型目录

| 模型 ID | 文件名 | 大小 | 最低 RAM | 下载 URL |
|---------|--------|------|---------|---------|
| `gemma4-e2b` | `gemma-4-E2B-it.litertlm` | 2.6 GB | 8 GB | `huggingface.co/litert-community/gemma-4-E2B-it-litert-lm` |
| `gemma4-e4b` | `gemma-4-E4B-it.litertlm` | 3.6 GB | 10 GB | `huggingface.co/litert-community/gemma-4-E4B-it-litert-lm` |

### 6.2 设备 RAM 推荐

```kotlin
fun recommendedModel(context: Context): ModelInfo {
    val totalRamGb = getDeviceRamGb(context)
    return if (totalRamGb >= 12) {
        AVAILABLE_MODELS.first { it.id == "gemma4-e4b" }  // 12GB+ → E4B
    } else {
        AVAILABLE_MODELS.first { it.id == "gemma4-e2b" }  // 其他 → E2B
    }
}
```

RAM 检测使用 `ActivityManager.MemoryInfo.totalMem`。

### 6.3 下载流程

```
存储空间检查 → 清理无效文件 → HTTP Range 断点续传 →
流式写入 (.downloading 临时文件) → 200ms 进度回调 →
文件大小验证 → 原子重命名为最终文件
```

#### 断点续传

```kotlin
val existingBytes = if (tempFile.exists()) tempFile.length() else 0L
if (existingBytes > 0) {
    requestBuilder.addHeader("Range", "bytes=$existingBytes-")
}
```

如果服务器不支持 Range 请求（返回 200 而非 206），会自动从头开始下载。

#### 文件验证

```kotlin
private fun isValidModelFile(file: File, model: ModelInfo): Boolean {
    val length = file.length()
    return length in expectedLowerBound(model)..expectedUpperBound(model)
}
// 容差: max(32MB, 文件大小的 5%)
```

### 6.4 模型可用性

支持两种来源：
- **MANAGED_DOWNLOAD**: 通过应用下载到 `getExternalFilesDir("models")` 的标准路径
- **LINKED_FILE**: 用户手动放置的模型文件

---

## 7. 第五层：ModelConfigRepository — LOCAL/CLOUD 配置管理

**文件**: `ModelConfigRepository.kt` (241 行)

### 7.1 配置数据模型

```kotlin
enum class ActiveModelMode { LOCAL, CLOUD }

data class ResolvedModelConfig(
    val activeMode: ActiveModelMode,      // 当前激活模式
    val local: LocalModelConfig,          // 本地模型配置
    val activeCloud: CloudModelConfig,    // 当前激活的云端配置
    val defaultCloud: CloudModelConfig    // 默认云端配置
)

data class LocalModelConfig(
    val modelPath: String,
    val modelId: String,
    val displayName: String,
    val backendPreference: String        // "CPU" 或 "GPU"
)
```

### 7.2 LOCAL 模式下的 AgentConfig 转换

```kotlin
fun toAgentConfig(temperature, maxIterations, streaming): AgentConfig {
    return if (activeMode == ActiveModelMode.LOCAL) {
        AgentConfig(
            apiKey = "",
            baseUrl = local.modelPath,     // ← baseUrl 复用为模型文件路径
            modelName = local.modelId,
            provider = LlmProvider.LOCAL,
            ...
        )
    } else { ... }
}
```

**关键设计**: LOCAL 模式下，`AgentConfig.baseUrl` 被重新定义为本地模型文件的绝对路径。

### 7.3 模式切换

```kotlin
// 切换到本地模式
fun activateLocal(modelPath: String, modelId: String) {
    KVUtils.setLocalModelPath(modelPath)
    KVUtils.setLlmProvider("LOCAL")
    KVUtils.setLlmModelName(modelId)
}

// 切换到云端模式
fun activateCloudSelection(modelId: String, explicitProviderName: String?, explicitBaseUrl: String?) { ... }
```

---

## 8. 第六层：LlmSessionManager — 会话便捷方法

**文件**: `LlmSessionManager.kt` (171 行)

### 8.1 自动路由

```kotlin
fun singleShot(prompt: String, temperature: Double = 0.3): String? {
    return if (ModelConfigRepository.snapshot().activeMode == ActiveModelMode.CLOUD) {
        singleShotCloud(prompt, temperature)
    } else {
        singleShotLocal(prompt, temperature)  // → LocalModelRuntime.runSingleShot()
    }
}
```

根据当前激活模式自动选择云端或本地推理。

### 8.2 本地推理快捷方法

```kotlin
fun singleShotLocal(systemPrompt: String, prompt: String, temperature: Double = 0.3): String? {
    val modelPath = ModelConfigRepository.snapshot().local.modelPath
    return LocalModelRuntime.runSingleShot(
        context = ClawApplication.instance,
        modelPath = modelPath,
        systemPrompt = systemPrompt,
        prompt = prompt,
        temperature = temperature
    ).text
}
```

---

## 9. 辅助类

### 9.1 LlmClientFactory

**文件**: `LlmClientFactory.kt` (26 行)

```kotlin
object LlmClientFactory {
    fun create(config: AgentConfig): LlmClient {
        return when (config.provider) {
            LlmProvider.OPENAI    → OpenAiLlmClient(config, httpClientBuilder)
            LlmProvider.ANTHROPIC → AnthropicLlmClient(config, httpClientBuilder)
            LlmProvider.LOCAL     → LocalLlmClient(config)
        }
    }
}
```

### 9.2 LlmClient 接口

**文件**: `LlmClient.kt` (27 行)

```kotlin
interface LlmClient {
    fun chat(messages: List<ChatMessage>, toolSpecs: List<ToolSpecification>): LlmResponse
    fun chatStreaming(messages: List<ChatMessage>, toolSpecs: List<ToolSpecification>, listener: StreamingListener): LlmResponse
    fun close() {}  // 默认空实现，仅 LocalLlmClient 需要释放 native 资源
}
```

### 9.3 LlmResponse

**文件**: `LlmResponse.kt` (18 行)

```kotlin
data class LlmResponse(
    val text: String?,
    val toolExecutionRequests: List<ToolExecutionRequest>,
    val tokenUsage: TokenUsage? = null,
    val modelName: String? = null
)
```

### 9.4 StreamingListener

**文件**: `StreamingListener.kt` (11 行)

```kotlin
interface StreamingListener {
    fun onPartialText(token: String)
    fun onComplete(response: LlmResponse)
    fun onError(error: Throwable)
}
```

### 9.5 DynamicOpenApiTool

**文件**: `LocalLlmClient.kt` 末尾 (第 578-615 行)

将 LangChain4j `ToolSpecification` 包装为 LiteRT-LM `OpenApiTool` 的内部类，仅声明 schema，不执行（`automaticToolCalling = false`）。

---

## 10. 完整推理链路追踪

以一次 Agent Loop 中的本地推理为例：

```
DefaultAgentService.runAgentLoop()
  │
  ├─ LlmClientFactory.create(config)
  │     └─ config.provider == LOCAL → new LocalLlmClient(config)
  │
  ├─ llmClient.chat(messages, toolSpecs)
  │     │
  │     ├─ [1] ensureEngine()
  │     │     └─ LocalModelRuntime.acquireSharedEngine(modelPath, preferCpu)
  │     │           └─ EngineHolder.getOrCreate(modelPath, cacheDir, Backend.GPU())
  │     │                 ├─ 命中缓存 → 返回现有 Engine
  │     │                 └─ 未命中 → Engine(EngineConfig).initialize()
  │     │                       └─ GPU 失败? → EngineHolder.getOrCreate(..., Backend.CPU())
  │     │
  │     ├─ [2] createConversation(systemPrompt, toolSpecs)  ← 首次或每8次
  │     │     ├─ ToolSpecification → OpenApiTool 转换
  │     │     ├─ ConversationConfig(automaticToolCalling = false)
  │     │     └─ LocalModelRuntime.openConversation(config, preferCpu)
  │     │           └─ engine.createConversation(config)
  │     │                 └─ 失败? → 5次重试 (GPU→CPU回退 + 引擎重置)
  │     │
  │     ├─ [3] 增量消息发送
  │     │     ├─ UserMessage → conversation.sendMessage(text)
  │     │     └─ ToolExecutionResultMessage → conversation.sendMessage(truncated_400_chars)
  │     │
  │     ├─ [4] parseResponse(response)
  │     │     ├─ SDK 返回 Message.toolCalls → 直接转换为 ToolExecutionRequest
  │     │     └─ 纯文本 → extractToolCalls(text) 四格式解析
  │     │
  │     └─ [5] GPU 推理失败? → fallbackToCpu() → 重试 chatInternal()
  │
  └─ 返回 LlmResponse(text, toolExecutionRequests)
        └─ DefaultAgentService 执行工具 → 下一轮迭代
```

---

## 11. 三级 GPU→CPU 回退机制

本地推理实现了 **三级 GPU→CPU 自动降级**，确保在各种设备上都能运行：

### 第一级：引擎初始化回退 (`LocalModelRuntime.acquireSharedEngine`)

```
尝试 Backend.GPU() 创建 Engine
  └─ 失败 (isGpuBackendFailure) → forceCpuEngine()
        ├─ KVUtils.setLocalBackendPreference("CPU")  ← 持久化偏好
        ├─ EngineHolder.close()                       ← 重置引擎
        └─ EngineHolder.getOrCreate(..., Backend.CPU())
```

### 第二级：对话创建回退 (`LocalModelRuntime.openConversation`)

```
5 次重试循环:
  ├─ attempt 1-2: GPU 失败 → forceCpuEngine(), forceCpu = true
  ├─ attempt 3: resetSharedEngine() 完全重置
  └─ attempt 4-5: 继续 CPU 重试
```

### 第三级：推理执行回退 (`LocalLlmClient.chat`)

```
chat() → chatInternal()
  └─ GPU 推理异常 (isGpuBackendFailure)
        └─ fallbackToCpu()
              ├─ gpuFailed = true
              ├─ conversation.close()
              ├─ LocalModelRuntime.forceCpuEngine()
              └─ chatInternal() 重试
```

### GPU 故障检测关键词

| 关键词 | 含义 |
|--------|------|
| `OpenCL` | OpenCL 库不可用 |
| `GPU` | GPU 初始化/运行失败 |
| `nativeSendMessage` | Native 层推理崩溃 |
| `Failed to create engine` | 引擎创建失败 |
| `compiled model` | 模型编译/加载失败 |

---

## 12. 四格式工具调用解析器

Gemma 4 模型可能输出多种格式的工具调用，`extractToolCalls()` 按优先级逐一尝试：

### Pattern 1: 标准 XML 标签（首选）

```xml
<tool_call>{"name": "tap", "arguments": {"x": 100, "y": 200}}</tool_call>
```

也支持 `<tool_call>tool_name{key:value}</tool_call>` 变体。

**正则**: `<tool_call>(.*?)</tool_call>`

### Pattern 2: Gemma 4 原生 Token 格式

```
<|tool_call>call:tap{x:<|"|>540<|"|>,y:<|"|>960<|"|>}<tool_call|>
```

其中 `<|"|>` 是 Gemma 4 的引号标记。

**正则**: `<\|tool_call>(.*?)<tool_call\|>`

`parseGemma4NativeCall()` 支持三种键值格式：
- `key:<|"|>value<|"|>` — Gemma 原生 token
- `key="value"` 或 `key:"value"` — 引号格式
- `key:value` — 裸值（数字/布尔）

还支持简单参数格式 `call:open_app("WhatsApp")`。

### Pattern 3: 代码块格式

````
```tool_call
{"name": "tap", "arguments": {"x": 100, "y": 200}}
```
````

**正则**: `` ```tool_call\s*\n(.*?)\n\s*``` ``

### Pattern 4: 遗留函数调用前缀

```
functioncall: {"name": "tap", "args": {"x": 100, "y": 200}}
```

**正则**: `(?:functioncall|function_call|tool_call)\s*:\s*(\{.*?\})`

注意此模式使用 `args` 而非 `arguments` 作为参数字段名。

### JSON 解析容错

`parseToolCallJson()` 包含多重容错：
- **自动闭合大括号**: 检测 `{` 和 `}` 数量不匹配时补齐
- **多工具调用处理**: `{...},{...}` 格式只取第一个
- **正则回退**: GSON 解析失败时用正则提取 name 和 arguments

---

## 13. 设计亮点总结

| # | 设计亮点 | 说明 |
|---|---------|------|
| 1 | **进程级引擎单例** | `EngineHolder` 避免 Chat↔Task 切换时 2-3s 引擎重建开销 |
| 2 | **三级 GPU→CPU 回退** | 引擎初始化、对话创建、推理执行三个层级自动降级，附带持久化偏好 |
| 3 | **Stateless→Stateful 桥接** | `processedMessageCount` 增量追踪，让 LangChain4j 无状态接口适配 LiteRT-LM 有状态会话 |
| 4 | **四格式工具调用解析** | 兼容 Gemma 4 多种输出格式：XML 标签、原生 Token、代码块、遗留前缀 |
| 5 | **SDK 错误恢复** | 当 SDK 无法解析工具调用时，从异常消息中提取原始输出，自行解析 |
| 6 | **对话回收机制** | 每 8 次 sendMessage 重建对话，防止上下文漂移 |
| 7 | **工具结果截断** | 400 字符限制，防止本地模型 token 溢出 |
| 8 | **HTTP Range 断点续传** | `.downloading` 临时文件 + Range 头实现大模型下载续传 |
| 9 | **RAM 自适应推荐** | `ActivityManager.MemoryInfo` 检测设备 RAM，8GB→E2B, 12GB+→E4B |
| 10 | **`automaticToolCalling = false`** | 工具执行权交给 `DefaultAgentService` 的 Agent Loop，而非 SDK 自动执行 |

---

## 14. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `EngineHolder.kt` | 111 | 进程级 LiteRT-LM Engine 单例 |
| `LocalModelRuntime.kt` | 186 | 运行时管理，GPU→CPU 回退，重试逻辑 |
| `LocalLlmClient.kt` | 616 | 核心推理客户端，Stateless↔Stateful 桥接，4 格式工具调用解析 |
| `LocalModelManager.kt` | 437 | 模型目录、下载（断点续传）、验证、删除 |
| `ModelConfigRepository.kt` | 241 | LOCAL/CLOUD 模式配置管理（MMKV 持久化） |
| `LlmSessionManager.kt` | 171 | 便捷方法（singleShot 自动路由） |
| `LlmClientFactory.kt` | 26 | 工厂模式：Provider → LlmClient |
| `LlmClient.kt` | 27 | 接口定义：chat / chatStreaming / close |
| `LlmResponse.kt` | 18 | 响应数据类：text + toolExecutionRequests |
| `StreamingListener.kt` | 11 | 流式回调接口 |

**总计**: ~1,844 行代码，覆盖从模型下载到推理执行的完整链路。

---

*文档生成时间: 2026-04-12*
