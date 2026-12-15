configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(PREDICTION_TEST_DEPENDS FileCheck count not prediction-opt attrib-opt)

add_lit_testsuite(check-instrument "Running the Prediction lit tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${PREDICTION_TEST_DEPENDS}
)
set_target_properties(check-instrument PROPERTIES FOLDER "Tests")
add_lit_testsuites(PREDICTION ${CMAKE_CURRENT_SOURCE_DIR} DEPENDS ${PREDICTION_TEST_DEPENDS})
