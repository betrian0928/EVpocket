import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
}

// The Qualcomm QNN runtime is distributed under Qualcomm's own proprietary licence. Public builds
// of this GPL-3.0 application leave it out rather than ship GPL code with it in one APK; build
// with -Pevpocket.qnn=true to run the DAGr RGB branch on the Hexagon NPU for your own use.
val withQnn = (findProperty("evpocket.qnn") as String?)?.toBoolean() ?: false

// Release signing comes from keystore.properties (git-ignored) or EVPOCKET_* environment
// variables in CI. Without either, assembleRelease still produces an unsigned APK.
val releaseSigning = Properties().apply {
    rootProject.file("keystore.properties").takeIf { it.isFile }?.inputStream()?.use { load(it) }
    System.getenv("EVPOCKET_KEYSTORE")?.takeIf { it.isNotBlank() }?.let { setProperty("storeFile", it) }
    System.getenv("EVPOCKET_KEYSTORE_PASSWORD")?.takeIf { it.isNotBlank() }?.let { setProperty("storePassword", it) }
    System.getenv("EVPOCKET_KEY_ALIAS")?.takeIf { it.isNotBlank() }?.let { setProperty("keyAlias", it) }
    System.getenv("EVPOCKET_KEY_PASSWORD")?.takeIf { it.isNotBlank() }?.let { setProperty("keyPassword", it) }
}

android {
    namespace = "com.example.handyevent"
    ndkVersion = "28.2.13676358"
    buildFeatures {
        // AGP 9 disables shader compilation by default. The Vulkan backend loads the
        // resulting SPIR-V asset directly, so this must remain explicitly enabled.
        shaders = true
    }
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        // The install identity of the public app; it cannot change after the first release
        // without breaking upgrades. The Kotlin namespace below stays com.example.handyevent.
        applicationId = "io.github.betrian0928.evpocket"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            // The research kernel targets the Snapdragon 8 Gen 3 in the Galaxy S24 Ultra.
            // Keeping the first feasibility build arm64-only avoids producing unmeasured ABIs.
            abiFilters += "arm64-v8a"
        }
        shaders {
            // Vulkan consumes SPIR-V. AGP compiles src/main/shaders ahead of time and packs
            // the result under assets/shaders for the headless native compute backend.
            glslcArgs += listOf("-O")
        }
    }

    signingConfigs {
        if (releaseSigning.getProperty("storeFile") != null) {
            create("release") {
                storeFile = rootProject.file(releaseSigning.getProperty("storeFile"))
                storePassword = releaseSigning.getProperty("storePassword")
                keyAlias = releaseSigning.getProperty("keyAlias")
                keyPassword = releaseSigning.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            signingConfigs.findByName("release")?.let { signingConfig = it }
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            isMinifyEnabled = false
        }
    }
    packaging {
        jniLibs {
            // The HTP skeleton is loaded by the DSP from a real file path, not from inside
            // the APK, so the native libraries must be extracted at install time.
            useLegacyPackaging = true
            // qnn-runtime ships every Hexagon generation. The Snapdragon 8 Gen 3 (SM8650) in
            // the S24 Ultra is HTP v75; v73 (8 Gen 2) is kept as the only other candidate.
            excludes += listOf(
                "**/libQnnDsp.so", "**/libQnnDspV66Skel.so", "**/libQnnDspV66Stub.so",
                "**/libQnnGpu.so",
                "**/libQnnHtpV68Skel.so", "**/libQnnHtpV68Stub.so",
                "**/libQnnHtpV69Skel.so", "**/libQnnHtpV69Stub.so",
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    testOptions {
        unitTests {
            // The register-translation logic (SensorConfigController) and the RAW
            // integrity verdict are worth testing off-device, but they log through
            // android.util.Log, whose stubs throw by default and take the test down
            // with them. Returning defaults keeps that pure logic JVM-testable.
            isReturnDefaultValues = true
            all {
                // Opt-in flags must be forwarded explicitly: -D lands on the Gradle JVM,
                // not on the forked test JVM that actually reads them.
                it.systemProperty(
                    "dumpSslaFeatures",
                    System.getProperty("dumpSslaFeatures") ?: ""
                )
                // The real-recording harness and its handyevent.* flags moved to :core with the layer
                // code (core/build.gradle.kts). The heap stays as it was for the remaining tests.
                it.maxHeapSize = "3g"
            }
        }
    }
    externalNativeBuild {
        ndkBuild {
            path = file("src/main/cpp/Android.mk")
        }
    }
}

// The PC command line (EvLayersCli, `./gradlew.bat evlayersJar`) is built by :core now:
// core/build/libs/evlayers.jar (core/build.gradle.kts).

dependencies {
    // Event layers, rules, EVT3 decoding, probes: the pure-JVM core shared with the PC tools.
    implementation(project(":core"))
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)
    implementation(libs.androidx.camera.video)
    implementation(libs.androidx.viewpager2)
    if (withQnn) {
        // ONNX Runtime built with the Qualcomm QNN execution provider (NPU / HTP). This package
        // carries the CPU and NNAPI providers but NOT XNNPACK; the RGB reference path therefore
        // runs on the plain CPU provider when QNN is unavailable. QNN's own runtime libraries
        // are not in the ORT package: Qualcomm publishes them separately, and the version must
        // match the QNN SDK the ORT build was compiled against (1.20.0 -> QNN 2.27, per the ORT
        // 1.20.0 release notes; there is no version-check override in this ORT version).
        implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.20.0")
        implementation("com.qualcomm.qti:qnn-runtime:2.27.0")
    } else {
        // Default build: no proprietary Qualcomm libraries in the APK. addQnn() then fails at
        // session creation and DagrRgbRunner falls back to XNNPACK, which this package carries.
        implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    }
    implementation("androidx.core:core-splashscreen:1.0.1")
    implementation("androidx.recyclerview:recyclerview:1.3.2")
    implementation("org.opencv:opencv:4.10.0")
    implementation("androidx.datastore:datastore-preferences:1.1.1")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}

