import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// PC data-processing app over :core (docs/PC_APP.md): opens an EVT3 RAW, plays it through the phone's own
// PlaybackEngine and LayerAssigner, draws it coloured by layer, and reads and writes the layers.json sidecars the
// phone and the Python suppliers use. Compose Multiplatform Desktop; the Compose plugins are applied here only, so
// the phone app's build classpath stays as it was.
plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.compose.multiplatform)
}

// Runs on Android Studio's JBR (JDK 21); no toolchain, so Gradle never provisions a JDK.
java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(project(":core"))
    // Compose runtime, foundation, Material and ui for this machine's OS, with the Skiko runtime for it.
    implementation(compose.desktop.currentOs)
    implementation(libs.compose.material)
    testImplementation(libs.junit)
}

// The phone's HUD font (JetBrains Mono, OFL) for time codes and counters, taken from the app instead of copied.
tasks.processResources {
    from(rootProject.file("app/src/main/res/font")) {
        include("*.ttf")
        into("fonts")
    }
}

// Skiko unpacks its native library into ~/.skiko by default; runs and tests started from Gradle keep it in the build
// directory instead (the system drive of the development machine is nearly full).
val skikoDataPath: String = layout.buildDirectory.dir("skiko").get().asFile.absolutePath

// The supplier manifest (tools/suppliers.json) and the Python scripts it names.
val toolsPath: String = rootProject.file("tools").absolutePath

tasks.withType<JavaExec>().configureEach {
    systemProperty("skiko.data.path", skikoDataPath)
    systemProperty("handyevent.tools", toolsPath)
    System.getProperty("handyevent.python")?.let { systemProperty("handyevent.python", it) }
    System.getProperty("handyevent.supplierWork")?.let { systemProperty("handyevent.supplierWork", it) }
    // Where MLPF verdict caches go (default: next to each RAW, like its .idx).
    System.getProperty("handyevent.cacheDir")?.let { systemProperty("handyevent.cacheDir", it) }
}

tasks.test {
    useJUnit()
    systemProperty("skiko.data.path", skikoDataPath)
    systemProperty("handyevent.tools", toolsPath)
    // Optional real-data check (DesktopRealDataTest): a RAW, an optional sidecar and where to write the frames.
    systemProperty("handyevent.desktopRaw", System.getProperty("handyevent.desktopRaw") ?: "")
    systemProperty("handyevent.desktopSidecar", System.getProperty("handyevent.desktopSidecar") ?: "")
    systemProperty("handyevent.desktopOut", System.getProperty("handyevent.desktopOut") ?: "")
    System.getProperty("handyevent.cacheDir")?.let { systemProperty("handyevent.cacheDir", it) }
    maxHeapSize = "3g"
}

compose.desktop {
    application {
        mainClass = "com.example.handyevent.desktop.MainKt"
        jvmArgs += listOf("-Xmx3g")
    }
}
