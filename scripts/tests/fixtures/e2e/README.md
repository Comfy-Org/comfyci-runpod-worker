# E2E index fixtures

A hand-made copy of the `results` branch of `Comfy-Org/regression-test-suite`
for `test_e2e_index.py`, written to the suite's schema 1 (`index.json`,
`coverage.json`, `runs/<run_id>.json` under `results/`). No real run is in
it.

- `19900000003` is the newest run, a failing smoke run. Its summary and its
  index entry carry keys outside the schema at several levels (`error_log`,
  `totals.workspace_id`, `areas.billing.stdout`, `tests[1].error`,
  `tests[1].attachments`), and one test title holds an email. The mirror
  drops the keys and masks the email.
- `19900000002` is a passing release run of cloud 1.52.0 with a flaky test.
- `19900000001` is a blocked dispatch run on its second attempt, so its
  `run_url` ends in `/attempts/2`.
- `coverage.json` carries catalog fields the coverage schema does not have
  (`source`, `notes`, an area's `description`) and a case title with an
  email.

The tests copy and change these files where they need a bad value.
