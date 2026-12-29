// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Out-of-line definition of Logger::get_instance() for the Windows / non-standalone case.
//
// See the comment on Logger in logger.hpp: MSVC has no equivalent of GCC/clang's
// -fvisibility=default that would let an inline function-local static get merged across a
// .exe/.dll boundary, so pipeline_tests.exe and libpipeline.dll would otherwise each compile
// their own independent Logger singleton (a set_log_level() call made from test code would then
// silently not affect logging performed inside the library). Compiling the ONE authoritative
// definition here -- inside libpipeline's own sources, declared PIPELINE_API in the header --
// guarantees every consumer that links against libpipeline.dll observes the same imported
// symbol instead of instantiating its own copy.
//
// This TU is a no-op everywhere else: non-Windows platforms keep the header-only inline
// definition (ELF/Mach-O already merge default-visibility weak symbols across DSOs correctly),
// and the isolated pipeline_genai_pkg_worker executable (which never links libpipeline) defines
// PIPELINE_LOGGER_STANDALONE to keep its own fully self-contained inline definition too.

#include "engine/core/logger.hpp"

#if defined(_WIN32) && !defined(PIPELINE_LOGGER_STANDALONE)

namespace ov {
namespace pipeline {

Logger& Logger::get_instance() {
    static Logger instance;
    return instance;
}

}  // namespace pipeline
}  // namespace ov

#endif
