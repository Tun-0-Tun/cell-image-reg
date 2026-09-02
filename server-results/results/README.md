# results

Empty in git on purpose. Everything here is produced by a run and is rebuilt
rather than tracked, so nothing stale can travel to the server or back.

- On the server, `bash scripts/run_server.sh` fills `runs/` and packages an
  archive with `scripts/collect_results.py`.
- Unpack that archive at the repository root and the tables land back under
  `runs/*/artifacts/`.
- `cellreg figures all --eval-run table2 --robustness-run robustness-intersection
  --severity-run severity` rebuilds every figure from them, on any machine, with
  no GPU.

`docs/server-run.md` has the full loop. Preliminary numbers from the legacy
checkpoints, and the caveats that come with them, are recorded inline in
`docs/paper-todo-answers.ru.md` rather than as files here.
