# programs of this package; OpenFOAM of Unity (UMass). Sourced by the jobs, in the folder of the package
if [ -z "$WM_PROJECT_DIR" ]; then module load openmpi/4.1.6 openfoam/2512; fi
export FOAM_USER_APPBIN=$PWD/bin PATH=$PWD/bin:$PATH
PY=python3; if [ -x "$PWD/venv/bin/python" ]; then PY=$PWD/venv/bin/python; elif [ -d "$PWD/pylib" ]; then export PYTHONPATH=$PWD/pylib; fi
