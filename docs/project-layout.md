# Project layout

```text
TAMA-M/
├── environment.yml                 # Meep and MPI environment
├── pyproject.toml                  # tama-m Python package
├── src/tama_m/
│   ├── specs.py                    # simulation and observation targets
│   ├── tda_objective.py            # single-target objective
│   └── broadband_tda_objective.py  # objectives over multiple bands and targets
├── native/                         # tama-m-native C++ package
│   ├── pyproject.toml
│   ├── CMakeLists.txt
│   ├── native_sampler.cpp
│   └── src/tama_m_native/
├── examples/
│   ├── broadband_point.py
│   └── broadband_point_reference.json
├── tests/common/                   # packaging and import checks
├── tests/meep/                     # numerical and MPI tests
└── docs/
```
