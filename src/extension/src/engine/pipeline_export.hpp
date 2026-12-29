// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// DLL export/import macro for pipeline.
// On Windows, WINDOWS_EXPORT_ALL_SYMBOLS handles most symbols, but
// const data members need explicit annotation.

#pragma once

#ifdef _WIN32
#ifdef pipeline_EXPORTS
#define PIPELINE_API __declspec(dllexport)
#else
#define PIPELINE_API __declspec(dllimport)
#endif
#else
#define PIPELINE_API
#endif
