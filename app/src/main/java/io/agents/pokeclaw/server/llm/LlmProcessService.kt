// Copyright 2026 PokeClaw (agents.io). All rights reserved.
// Licensed under the Apache License, Version 2.0.

package io.agents.pokeclaw.server.llm

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import io.agents.pokeclaw.R
import io.agents.pokeclaw.agent.llm.LocalModelManager
import io.agents.pokeclaw.utils.KVUtils
import io.agents.pokeclaw.utils.XLog
import com.tencent.mmkv.MMKV

/**
 * Android Service that hosts [LocalLlmServer] in a **separate process** (`:llm`).
 *
 * The process separation is declared in AndroidManifest.xml:
 *   <service android:name=".server.llm.LlmProcessService"
 *            android:process=":llm" ... />
 *
 * This service is a self-contained entry point:
 *  1. Initialises MMKV (needed in the `:llm` process since Application.onCreate() only runs in the default process)
 *  2. Starts the NanoHTTPD-based OpenAI-compatible HTTP server on port 8086
 *  3. Auto-detects and loads the best available local model
 *  4. Runs as a foreground service with a notification
 *
 * Control from the main process:
 *   - Start: `LlmServiceController.start(context)`
 *   - Stop:  `LlmServiceController.stop(context)`
 */
class LlmProcessService : Service() {

    companion object {
        private const val TAG = "LlmProcessService"
        private const val CHANNEL_ID = "pokeclaw_llm_service"
        private const val NOTIFICATION_ID = 2001

        private const val ACTION_START = "io.agents.pokeclaw.LLM_START"
        private const val ACTION_STOP = "io.agents.pokeclaw.LLM_STOP"
        private const val EXTRA_MODEL_PATH = "extra_model_path"
        private const val EXTRA_PREFER_CPU = "extra_prefer_cpu"
        private const val EXTRA_MAX_CONTEXT_LENGTH = "extra_max_context_length"

        @Volatile
        private var serverInstance: LocalLlmServer? = null

        /**
         * Build an explicit start intent. If [modelPath] is null the service will
         * auto-detect the best downloaded model.
         *
         * @param maxContextLength KV-cache size in tokens (default 8192).
         *        Typical values: 4096, 8192, 16384, 32768.
         */
        fun startIntent(
            context: Context,
            modelPath: String? = null,
            preferCpu: Boolean = false,
            maxContextLength: Int = LocalLlmServer.DEFAULT_MAX_TOKENS,
        ): Intent {
            return Intent(context, LlmProcessService::class.java).apply {
                action = ACTION_START
                modelPath?.let { putExtra(EXTRA_MODEL_PATH, it) }
                putExtra(EXTRA_PREFER_CPU, preferCpu)
                putExtra(EXTRA_MAX_CONTEXT_LENGTH, maxContextLength)
            }
        }

        fun stopIntent(context: Context): Intent {
            return Intent(context, LlmProcessService::class.java).apply {
                action = ACTION_STOP
            }
        }
    }

    private var server: LocalLlmServer? = null

    override fun onCreate() {
        super.onCreate()
        XLog.e(TAG, "onCreate — :llm process starting")

        // MMKV must be initialized in each process
        MMKV.initialize(this)

        createNotificationChannel()
        startForeground(NOTIFICATION_ID, buildNotification("Starting…"))
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                XLog.i(TAG, "Received STOP action")
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                val modelPath = intent?.getStringExtra(EXTRA_MODEL_PATH)
                val preferCpu = intent?.getBooleanExtra(EXTRA_PREFER_CPU, false) ?: false
                val maxContextLength = intent?.getIntExtra(
                    EXTRA_MAX_CONTEXT_LENGTH,
                    LocalLlmServer.DEFAULT_MAX_TOKENS
                ) ?: LocalLlmServer.DEFAULT_MAX_TOKENS
                startServer(modelPath, preferCpu, maxContextLength)
            }
        }
        return START_STICKY
    }

    private fun startServer(explicitModelPath: String?, preferCpu: Boolean, maxContextLength: Int) {
        if (server?.isAlive == true) {
            XLog.i(TAG, "Server already running, skipping start")
            updateNotification("Running · ${server?.status?.name}")
            return
        }

        Thread({
            try {
                val srv = LocalLlmServer(this, LocalLlmServer.DEFAULT_PORT, maxContextLength)
                srv.start()
                server = srv
                serverInstance = srv
                XLog.i(TAG, "HTTP server started on port ${LocalLlmServer.DEFAULT_PORT}")

                // Resolve model path
                val modelPath = explicitModelPath ?: resolveModelPath()
                if (modelPath == null) {
                    XLog.e(TAG, "No model available to load")
                    updateNotification("No model found")
                    return@Thread
                }

                XLog.i(TAG, "Loading model: $modelPath (preferCpu=$preferCpu)")
                updateNotification("Loading model…")

                val ok = srv.loadModel(modelPath, preferCpu)
                if (ok) {
                    updateNotification("Ready · ${modelPath.substringAfterLast("/")}")
                } else {
                    updateNotification("Failed: ${srv.lastError?.take(60)}")
                }
            } catch (e: Exception) {
                XLog.e(TAG, "startServer failed", e)
                updateNotification("Error: ${e.message?.take(60)}")
            }
        }, "llm-server-init").start()
    }

    private fun resolveModelPath(): String? {
        // 1. Check KVUtils for user-configured local model path
        val configuredPath = KVUtils.getLocalModelPath()
        if (configuredPath.isNotBlank() && java.io.File(configuredPath).exists()) {
            return configuredPath
        }

        // 2. Auto-detect the best available downloaded model
        val bestModel = LocalModelManager.bestSupportedModel(this)
        if (bestModel != null) {
            val path = LocalModelManager.getModelPath(this, bestModel)
            if (path != null) return path
        }

        // 3. Try any downloaded model
        for (model in LocalModelManager.AVAILABLE_MODELS) {
            val path = LocalModelManager.getModelPath(this, model)
            if (path != null) return path
        }

        return null
    }

    override fun onDestroy() {
        XLog.i(TAG, "onDestroy — shutting down server")
        try {
            server?.unloadModel()
            server?.stop()
        } catch (e: Exception) {
            XLog.e(TAG, "Shutdown error", e)
        }
        server = null
        serverInstance = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    // ── Notification ────────────────────────────────────────────────

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Local LLM Service",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "On-device LLM inference service"
                setShowBadge(false)
            }
            val nm = getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(text: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("PokeClaw · Local LLM")
            .setContentText(text)
            .setSmallIcon(R.drawable.ic_launcher)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
    }

    private fun updateNotification(text: String) {
        try {
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.notify(NOTIFICATION_ID, buildNotification(text))
        } catch (e: Exception) {
            XLog.w(TAG, "updateNotification failed", e)
        }
    }
}
