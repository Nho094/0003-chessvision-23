project(
  'chessvision',
  'c',
  version : '1.0.0',
  default_options : ['warning_level=2', 'c_std=c11', 'optimization=2'],
)

project_root = meson.project_source_root()

executable(
  'ChessVision',
  'packaging/linux/launcher.c',
  c_args : ['-DCHESSVISION_PROJECT_DIR="' + project_root + '"'],
  install : true,
)
