set(_patch "${CMAKE_CURRENT_LIST_DIR}/sycl_tla_block2d_llp64.patch")
execute_process(
  COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_patch}"
  RESULT_VARIABLE _already_applied
  OUTPUT_QUIET ERROR_QUIET
)
if(NOT _already_applied STREQUAL "0")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply "${_patch}"
    RESULT_VARIABLE _result
  )
  if(NOT _result STREQUAL "0")
    message(FATAL_ERROR "Could not apply the SYCL-TLA Windows Block2D backport: ${_result}")
  endif()
endif()
