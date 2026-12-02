> 历史资料：路径、配置和阶段安排可能已失效；当前指导见 ../project_guide.md，运行方式见 ../../README.md。

# Repository Agent Instructions

## Source-reading preference

- Prefer reading the repository's local source files directly with `rg`, `sed`, `find`, and focused file reads.
- Avoid commands such as `conda run ... python -c "import inspect; ..."` for exploring third-party `mjlab` or `rsl_rl` internals. Use them only when a public API cannot be verified from local source or when a runtime smoke test is necessary.
- Do not deep-scan third-party `site-packages/mjlab` or `site-packages/rsl_rl` unless the current task is blocked by a specific API question.
- Before exploring the repository broadly, read `@unitree_rl_mjlab_project_guide.md` ([unitree_rl_mjlab_project_guide.md](unitree_rl_mjlab_project_guide.md)); it defines the project route, file responsibilities, and scan boundaries.
- For RL environment work, prefer the local `src/tasks/velocity/` and `src/tasks/velocity/config/<robot>/` files. Treat `mjlab` and `rsl_rl` as external dependencies unless the task explicitly requires an API check.
- Do not scan or modify `deploy/`, `simulate/`, or runtime `logs/` for ordinary environment, reward, or algorithm work.

