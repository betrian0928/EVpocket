import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Pure-JVM core shared by the phone app (:app) and the PC tools: the event-layer model and its rules, the layer
// assigner, automatic layering, the identity and A/B probes, EVT3 decoding (sequential, time index, span-parallel),
// MLPF, npy export and the evlayers CLI (docs/PC_PIPELINE.md). Same package as the app (com.example.handyevent), so
// the app uses these classes without imports. Nothing here may depend on android.*: such code stays in :app.
plugins {
    alias(libs.plugins.kotlin.jvm)
}

// Java 11 bytecode like the app (app/build.gradle.kts compileOptions). Set explicitly, without a toolchain, so Gradle
// never provisions a JDK: the build runs on Android Studio's JBR.
java {
    sourceCompatibility = JavaVersion.VERSION_11
    targetCompatibility = JavaVersion.VERSION_11
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_11)
    }
}

dependencies {
    testImplementation(libs.junit)
}

tasks.test {
    useJUnit()
    // Opt-in flags must be forwarded explicitly: -D lands on the Gradle JVM, not on the forked test JVM that reads them.
    // Real-recording harness (RealRecordingHarnessTest): path of an EVT3 RAW on this machine and where to write its
    // reports; both empty = those tests are skipped.
    systemProperty("handyevent.realRaw", System.getProperty("handyevent.realRaw") ?: "")
    systemProperty("handyevent.realOut", System.getProperty("handyevent.realOut") ?: "")
    // Optional: a layer sidecar for the real-recording census (LayerCensusTest).
    systemProperty("handyevent.realSidecar", System.getProperty("handyevent.realSidecar") ?: "")
    // Optional: a motion-field sidecar (tools/motion_field_fit.py output) for the parity test.
    systemProperty("handyevent.mfSidecar", System.getProperty("handyevent.mfSidecar") ?: "")
    // Optional: an ego-field sidecar (tools/ego_field_supplier.py output) for its parity test.
    systemProperty("handyevent.egoSidecar", System.getProperty("handyevent.egoSidecar") ?: "")
    // Optional: families of the preprocessing-strength sweep (research doc §11.5c), "all" or a comma list.
    systemProperty("handyevent.sweep", System.getProperty("handyevent.sweep") ?: "")
    // The harness buffers whole 40 ms windows of a dense recording (s1: ~2.2 M events a window) in the assigner,
    // the A/B accumulator and the span decoder at once.
    maxHeapSize = "3g"
}

// PC command line over the core (EvLayersCli; tools/README.md, docs/PC_PIPELINE.md): the core classes plus the
// Kotlin stdlib in one runnable jar. `./gradlew.bat evlayersJar`, then
// `java -jar core/build/libs/evlayers.jar info --raw <evt3.raw>`.
tasks.register<Jar>("evlayersJar") {
    group = "handyevent"
    description = "Runnable jar of the PC event-layers CLI (EvLayersCli): the core classes plus the Kotlin stdlib"
    archiveFileName.set("evlayers.jar")
    destinationDirectory.set(layout.buildDirectory.dir("libs"))
    manifest { attributes("Main-Class" to "com.example.handyevent.EvLayersCli") }
    from(sourceSets.main.get().output)
    from(configurations.runtimeClasspath.map { cp ->
        cp.filter { it.name.startsWith("kotlin-stdlib") }.map { zipTree(it) }
    })
    duplicatesStrategy = DuplicatesStrategy.EXCLUDE
    exclude("META-INF/*.SF", "META-INF/*.DSA", "META-INF/*.RSA", "META-INF/versions/**")
}
