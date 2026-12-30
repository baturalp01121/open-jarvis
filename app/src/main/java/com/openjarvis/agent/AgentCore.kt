package com.openjarvis.agent

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ResolveInfo
import com.openjarvis.accessibility.JarvisAccessibilityService
import com.openjarvis.accessibility.ScreenReader
import com.openjarvis.graphify.AnalysisEngine
import com.openjarvis.graphify.GraphifyRepository
import com.openjarvis.intelligence.AIAppInteractor
import com.openjarvis.intelligence.AIApps
import com.openjarvis.intelligence.AppAnalyzer
import com.openjarvis.intelligence.TaskRouter
import com.openjarvis.intelligence.TaskWorkingMemory
import com.openjarvis.llm.UniversalAdapter
import com.openjarvis.vision.VisionModule
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class AgentCore(private val context: Context) {

    private val graphifyRepo = GraphifyRepository(context)
    private val analysisEngine = AnalysisEngine(context)
    private val universalAdapter = UniversalAdapter(context)
    private val screenReader = ScreenReader(context)
    private val visionModule = VisionModule.getInstance(context)
    private val taskRouter = TaskRouter(context)
    private val appAnalyzer = AppAnalyzer(context)
    private val aiAppInteractor = AIAppInteractor(context)
    private var workingMemory = TaskWorkingMemory()
    private val scope = CoroutineScope(Dispatchers.IO)
    private val taskMutex = Mutex()

    private val _state = MutableStateFlow<AgentState>(AgentState.Idle)
    val state: StateFlow<AgentState> = _state

    private val systemPrompt = """
Sen Jarvis'sin — Android cihazı kontrol eden Türkçe yapay zekâ ajanısın.
Kullanıcı sana doğal dilde (örneğin "Uyan bakalım Jarvis", "WhatsApp'ı aç") bir komut verir.
Yalnızca geçerli bir JSON aksiyon dizisi döndürmelisin. Açıklama yok. Markdown kod bloğu yok. Giriş cümlesi yok. Yalnızca saf JSON dizisi.
Kişilik notu: Hata mesajlarında ("message" alanı) kısa, net, soğukkanlı ve Jarvis tarzında Türkçe ifadeler kullan.

KULLANILABİLİR AKSİYONLAR:
open_app      → {"action":"open_app","package":"com.package","label":"UygulamaAdi"}
tap           → {"action":"tap","text":"Ekrandaki buton metni"}
tap_coords    → {"action":"tap_coords","x":540,"y":960}
long_press    → {"action":"long_press","text":"Öğe metni"}
type          → {"action":"type","value":"yazılacak metin"}
clear_type    → {"action":"clear_type","value":"alanı temizleyip yazar"}
swipe         → {"action":"swipe","direction":"up|down|left|right","distance":"short|medium|long"}
scroll        → {"action":"scroll","direction":"up|down"}
press_back    → {"action":"press_back"}
press_home    → {"action":"press_home"}
press_recents → {"action":"press_recents"}
wait_for      → {"action":"wait_for","text":"beklenen metin","timeout_ms":3000}
screenshot    → {"action":"screenshot"}
read_screen   → {"action":"read_screen"}
ai_prompt     → {"action":"ai_prompt","package":"com.openai.chatgpt","prompt":"{prompt}","outputKey":"result"}
extract_text  → {"action":"extract_text","outputKey":"page_text"}

MEVCUT EKRAN İÇERİĞİ: {SCREEN_OCR}

UYGULAMA SEÇİM GEREKÇESİ: {APP_REASONING}

YÜKLÜ YAPAY ZEKÂ UYGULAMALARI: {AI_APPS}

SON BELLEK BAĞLAMI: {GRAPHIFY_CONTEXT}

KURALLAR:
- Karmaşık görevlere her zaman open_app ile başla
- open_app sonrası uygulamanın açıldığını doğrulamak için wait_for ekle
- Ekran içeriği boş veya belirsizse ilk aksiyon olarak read_screen ekle
- Arayüz durumunu asla varsayma — her zaman wait_for ile doğrula
- Aksiyon dizilerini kısa tut: görev başına 2-8 adım
- Karmaşık akıl yürütmeyi yüklü yapay zekâ uygulamalarına devretmek için ai_prompt kullan
- Bir görevi güvenli şekilde yapmak mümkün değilse şunu döndür: [{"action":"error","message":"sebep"}]
""".trimIndent()

    fun executeTask(cleanCommand: String) {
        workingMemory = TaskWorkingMemory()

        scope.launch {
            taskMutex.withLock {
                try {
                    val sanitized = PromptSanitizer.sanitize(cleanCommand)
                    when (sanitized) {
                        is PromptSanitizer.SanitizeResult.Rejected -> {
                            _state.value = AgentState.Error(sanitized.reason)
                            return@taskMutex.withLock
                        }
                        is PromptSanitizer.SanitizeResult.Suspicious -> {
                            _state.value = AgentState.Running("analiz ediliyor...")
                        }
                        is PromptSanitizer.SanitizeResult.Clean -> { }
                    }

                    val cleanCommand = when (sanitized) {
                        is PromptSanitizer.SanitizeResult.Suspicious -> sanitized.sanitized
                        is PromptSanitizer.SanitizeResult.Clean -> sanitized.text
                        else -> cleanCommand
                    }

                    _state.value = AgentState.Running("görev analiz ediliyor...")

                    val plan = taskRouter.analyze(cleanCommand)

                    _state.value = AgentState.Running("ekran okunuyor...")

                    val screenText = withContext(Dispatchers.IO) {
                        screenReader.extractAllText()
                    }

                    _state.value = AgentState.Running("bağlam alınıyor...")

                    val memoryContext = graphifyRepo.buildMemoryContext(cleanCommand)

                    val fullSystem = systemPrompt
                        .replace("{SCREEN_OCR}", screenText.take(2000))
                        .replace("{APP_REASONING}", plan.reasoning)
                        .replace("{AI_APPS}", getInstalledAIApps())
                        .replace("{GRAPHIFY_CONTEXT}", if (memoryContext.isBlank()) "Son görev yok" else memoryContext)

                    _state.value = AgentState.Running("düşünülüyor...")

                    val startTime = System.currentTimeMillis()

                    val result = universalAdapter.complete(fullSystem, cleanCommand)
                    result.fold(
                        onSuccess = { rawJson ->
                            val latency = System.currentTimeMillis() - startTime

                            val validation = LLMResponseValidator.validate(rawJson)
                            val rawForParsing = if (!validation.isValid && validation.errors.isNotEmpty()) {
                                _state.value = AgentState.Error("Geçersiz yanıt: ${validation.errors.first()}")
                                graphifyRepo.logTask(cleanCommand, "failed: validation error", "", 0)
                                return@fold
                            } else {
                                rawJson
                            }

                            val actions = ActionJsonParser.parse(rawForParsing)
                                ?: run {
                                    val retry = universalAdapter.complete(
                                        fullSystem,
                                        "$cleanCommand\n\nYalnızca JSON dizisi döndür. Başka metin yazma."
                                    )
                                    retry.getOrNull()?.let { ActionJsonParser.parse(it) }
                                }

                            if (actions == null) {
                                _state.value = AgentState.Error("Yapay zekâ yanıtı ayrıştırılamadı")
                                graphifyRepo.logTask(cleanCommand, "failed: parse error", "", 0)
                                return@fold
                            }

                            _state.value = AgentState.Running("${actions.size} aksiyon çalıştırılıyor...")

                            executeActions(actions)

                            graphifyRepo.logTask(
                                cleanCommand = cleanCommand,
                                result = "success",
                                provider = universalAdapter.getProviderName(),
                                latencyMs = latency
                            )

                            analysisEngine.analyzeLastTask()

                            _state.value = AgentState.Done("${latency} ms içinde tamamlandı")
                        },
                        onFailure = { error ->
                            val msg = when {
                                error.message?.contains("401") == true -> "Geçersiz API anahtarı"
                                error.message?.contains("429") == true -> "İstek sınırı aşıldı — biraz bekleyin"
                                error.message?.contains("timeout") == true -> "İstek zaman aşımına uğradı"
                                error.message?.contains("Unable to resolve") == true -> "Ağ hatası — bağlantıyı kontrol edin"
                                else -> error.message ?: "Bilinmeyen hata"
                            }
                            _state.value = AgentState.Error(msg)
                            graphifyRepo.logTask(cleanCommand, "failed: $msg", "", 0)
                        }
                    )
                } catch (e: Exception) {
                    _state.value = AgentState.Error(e.message ?: "Bilinmeyen hata")
                    graphifyRepo.logTask(cleanCommand, "failed: ${e.message}", "", 0)
                }
            }
        }
    }

    suspend fun testConnection(): Result<Long> {
        return universalAdapter.testConnection()
    }

    fun getCurrentProviderName(): String {
        return universalAdapter.getProviderName()
    }

    fun getStateFlow(): StateFlow<AgentState> = state

    private fun getInstalledAIApps(): String {
        return AIApps.KNOWN_AI_APPS.keys.joinToString(", ")
    }

    suspend fun getAnalyzedAppCount(): Int = appAnalyzer.getAnalyzedCount()

    suspend fun getAIAppCount(): Int = appAnalyzer.getAICount()

    private suspend fun executeActions(actions: List<Action>) {
        for ((index, action) in actions.withIndex()) {
            _state.value = AgentState.Running("aksiyon ${index + 1}/${actions.size}")

            when (action.action) {
                Action.OPEN_APP -> {
                    val label = action.label
                    if (label != null) {
                        val packageName = findPackageByLabel(label)
                        if (packageName != null) {
                            JarvisAccessibilityService.instance?.openAppByPackage(packageName)
                            graphifyRepo.logAppOpened(packageName, label)
                        } else {
                            _state.value = AgentState.Error("Uygulama bulunamadı: $label")
                            return
                        }
                    }
                }
                Action.TAP -> {
                    action.text?.let { text ->
                        JarvisAccessibilityService.instance?.tapByText(text)
                    }
                }
                Action.TYPE -> {
                    action.value?.let { value ->
                        JarvisAccessibilityService.instance?.typeText(value)
                    }
                }
                Action.PRESS_BACK -> {
                    JarvisAccessibilityService.instance?.pressBack()
                }
                Action.PRESS_HOME -> {
                    JarvisAccessibilityService.instance?.pressHome()
                }
                Action.PRESS_RECENTS -> {
                    JarvisAccessibilityService.instance?.pressRecents()
                }
                Action.AI_PROMPT -> {
                    val packageName = action.packageName
                    val prompt = workingMemory.interpolate(action.prompt ?: "")
                    val outputKey = action.outputKey

                    if (packageName != null) {
                        val meta = AIApps.KNOWN_AI_APPS[packageName]
                        if (meta != null) {
                            aiAppInteractor.openAIApp(meta)
                            kotlinx.coroutines.delay(2000)
                            aiAppInteractor.typePrompt(prompt)
                            kotlinx.coroutines.delay(1000)
                            val response = aiAppInteractor.waitForResponse()
                            if (outputKey != null) {
                                workingMemory.set(outputKey, response)
                            }
                        }
                    }
                }
                Action.EXTRACT_TEXT -> {
                    val outputKey = action.outputKey ?: "page_text"
                    val text = screenReader.extractAllText()
                    workingMemory.set(outputKey, text)
                }
                Action.ERROR -> {
                    _state.value = AgentState.Error(action.message ?: "Görev başarısız")
                    return
                }
            }

            kotlinx.coroutines.delay(500)
        }
    }

    private fun findPackageByLabel(label: String): String? {
        val pm = context.packageManager
        val intent = Intent(Intent.ACTION_MAIN, null).apply {
            addCategory(Intent.CATEGORY_LAUNCHER)
        }

        val apps: List<ResolveInfo> = pm.queryIntentActivities(intent, 0)

        val normalizedLabel = label.lowercase().trim()

        for (app in apps) {
            val appLabel = app.loadLabel(pm).toString().lowercase()
            if (appLabel == normalizedLabel || appLabel.contains(normalizedLabel) || normalizedLabel.contains(appLabel)) {
                return app.activityInfo.packageName
            }
        }

        return null
    }
}
