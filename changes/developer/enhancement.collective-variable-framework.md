- Add basic framework structure (data handling and reading) for collective variables
- Add `out::CvOutput`, `EngineOutput::writeCvFile`, `Bias::describe()` and a `BiasManager` that owns the CVs, refreshes their values in `apply()` and keeps per-step bias energies.

