# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.20)
project(webkam-studio-tray VERSION 0.1.2 LANGUAGES CXX)

set(QT_MIN_VERSION "6.6.0")
set(KF_MIN_VERSION "6.0.0")

find_package(ECM ${KF_MIN_VERSION} REQUIRED NO_MODULE)
set(CMAKE_MODULE_PATH ${ECM_MODULE_PATH})

include(KDEInstallDirs)
include(KDECMakeSettings)
include(KDECompilerSettings NO_POLICY_SCOPE)
include(FeatureSummary)

find_package(Qt6 ${QT_MIN_VERSION} REQUIRED COMPONENTS Core Gui Widgets DBus)
set(CMAKE_AUTORCC ON)
find_package(KF6StatusNotifierItem ${KF_MIN_VERSION} REQUIRED)
find_package(KF6GlobalAccel ${KF_MIN_VERSION} REQUIRED)

add_executable(webkam-studio-tray
    src/main.cpp
    src/client.cpp
    src/tunerwindow.cpp
    src/backgrounds.cpp
    src/reactions.cpp
    src/outputwindow.cpp
    icons/icons.qrc
)
target_compile_definitions(webkam-studio-tray PRIVATE SCTRAY_VERSION="${PROJECT_VERSION}")
target_link_libraries(webkam-studio-tray PRIVATE Qt6::Widgets Qt6::DBus KF6::StatusNotifierItem KF6::GlobalAccel)

install(TARGETS webkam-studio-tray ${KDE_INSTALL_TARGETS_DEFAULT_ARGS})
install(FILES io.github.webkam_studio.Tray.desktop DESTINATION ${KDE_INSTALL_APPDIR})
install(FILES icons/webkam-studio-tray.svg icons/webkam-studio-tray-idle.svg
        DESTINATION ${KDE_INSTALL_ICONDIR}/hicolor/scalable/apps)

feature_summary(WHAT ALL FATAL_ON_MISSING_REQUIRED_PACKAGES)
