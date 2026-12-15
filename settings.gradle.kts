pluginManagement {
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}
plugins {
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "HandyEvent"
include(":app")
// Pure-JVM core shared by the phone app and the PC tools (event layers, rules, EVT3 decoding, probes, evlayers CLI).
include(":core")
// PC data-processing app (Compose Multiplatform Desktop) over :core: open a RAW, play it, colour by layer, sidecars.
include(":desktop")
