// RoPlay Ray-Ban recorder: records the Ray-Ban Meta camera stream (Meta Wearables Device Access
// Toolkit, DAT) with per-frame timestamps and take labels. Build steps: capture/README.md.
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

dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  repositories {
    google()
    mavenCentral() // DAT is on Maven Central under com.meta.wearable (DAT 1.1.0)
  }
}

rootProject.name = "RayBanRecorder"

include(":app")
