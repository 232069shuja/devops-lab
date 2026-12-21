# Capstone progress

Tracks this project against *DevOps_Lab_SemesterVII_Project_Final.pdf* (5 modules, 20% each).

- **Last audited:** 21 Dec 2026
- **Deadline in the brief:** 19 Dec 2026, 11:59 PM. **Already passed.** Confirm late submission or an extension with the instructor.
- **Submit:** GitHub repo + project PDF

**Legend:** `[x]` done and checked · `[~]` partly done · `[ ]` not started · `[?]` can't be confirmed from this folder

## Summary

| Module | Status | Main gap |
|---|---|---|
| 1. Git, dataset, separate CI | Partial | No PHP CI, Composer, PHPUnit or `dataset/` |
| 2. Docker and Compose | Mostly done | No `.env`, image tags or custom network |
| 3. Integration and E2E gate | Partial | No login or records, no E2E pipeline, UI defaults to Flask |
| 4. AWS EC2 | No evidence | Nothing in the project shows a deployment |
| 5. Ansible and paper | Partial | Playbook not applied to the current containers; paper lacks the DevOps section |

## Module 1: Source control and separate CI (20%)

- [x] Backend, frontend, model, Ansible and paper in one monorepo layout
- [~] Structure matches the brief: Python service is in `backend/`, the brief calls it `ml-service/`
- [ ] `dataset/` with a CSV/JSON sample, data dictionary and preprocessing scripts (data is gitignored; only a Hugging Face link exists)
- [?] Branches `main`, `develop`, `feature/*`. This folder has no `.git`, so history can't be checked
- [ ] Composer for PHP (`composer.json`, `composer.lock`)
- [~] PHP tests: 50 checks pass, but in a custom script (`backend-php/tests/run_tests.php`), not PHPUnit
- [ ] PHPStan / `php -l` validation
- [ ] `backend-ci.yml`: Composer install, lint, PHPStan, PHPUnit, archive artifacts; backend paths only
- [~] `frontend-ci.yml`: `ci.yml` already runs `npm ci`, tests and build, but is combined with Python and has no path filter
- [ ] Frontend lint (no ESLint configured)
- [ ] Failure isolation: separate workflows with path filters
- [ ] Screenshots of green runs

## Module 2: Containers (20%)

- [x] Separate Dockerfiles for PHP, Python and Angular (frontend is multi-stage)
- [x] One command starts all three services; all report healthy
- [~] `.dockerignore`: one shared root file. Add `vendor/` and `.env`, plus one per service
- [~] PHP runs on the built-in development server (`php -S`). The brief suggests PHP-FPM + Nginx or Apache
- [ ] Semantic image tags (`v1.0.0` and `latest`)
- [ ] `.env` configuration and a committed `.env.example` (values are hardcoded in Compose); add `.env` to `.gitignore`
- [ ] Custom named bridge network (currently Compose's default network)
- [ ] Saved `docker compose ps` output as evidence

## Module 3: Integration and E2E gate (20%)

- [x] PHP REST API: `/health`, `/predict`, `/probe`
- [x] CORS preflight works on the PHP API
- [x] Nginx proxies `/api/php/` and `/api/python/` across containers
- [x] PHP and Python return the same score on a test input
- [~] UI uses PHP: it defaults to browser-only scoring, and its server option defaults to Flask at `http://127.0.0.1:5000`
  - On EC2 that address is the visitor's own computer, so server mode would fail. Default to `/api/php` instead
- [ ] User registration and login, with sessions
- [ ] Record/catalog listing and details (for example, saved predictions), probably needs a database service
- [ ] Submit text, store the result and verify it end to end
- [ ] `integration-e2e.yml`: start Compose, run E2E tests, block deployment on failure
- [ ] Existing `pages.yml` deploys on every push to `main` without an E2E gate; bring it under the gate or retire it
- [ ] UI screenshots with live PHP and research responses

## Module 4: AWS EC2 (20%)

No EC2 files, address or screenshots exist in the project. The AWS account itself was not checked.

- [?] EC2 instance (Ubuntu or Amazon Linux) with SSH key pair
- [?] Docker Engine and Compose plugin installed on it
- [?] Security Group: only 22, 80/443 and needed app ports (restrict 22 to your IP)
- [?] Stack deployed and reachable at a public IP or domain
- [ ] Frontend published on port 80 (currently 4200)
- [ ] Evidence: instance specs, inbound rules screenshot, live browser screenshot

## Module 5: Ansible and paper (20%)

**Ansible**
- [x] `inventory.ini` targets all three containers through `community.docker.docker`
- [x] `install_monitoring.yml` written to install and verify `curl`, `htop`, `procps`
- [ ] Run it: `htop` is missing from all three current containers
- [ ] Run it a second time to prove `changed=0`
- [ ] Save the terminal output as evidence
- [ ] Fix the Windows command in `ansible/README.md`: its `python:3.12-slim` image has no Docker CLI, which this connection plugin needs

**Paper**
- [x] Full manuscript drafted in IEEE LaTeX (`paper/ieee/paper.tex`) with results and figures
- [~] Template is the IEEE *conference* class; the brief asks for the target *journal's* template. Choose the journal first
- [ ] "System Architecture, DevOps Pipeline & Reproducibility" section
- [ ] Compile in Overleaf. `paper/README.md` says the LaTeX was never compiled
- [ ] Commit the compiled PDF as `paper/Journal_Manuscript.pdf`
- [ ] Separate `.bib` file (references are currently inside the `.tex`)
- [ ] Set the author affiliation

## README.md requirements

- [~] 1. Research and dataset: good, but the novel contribution needs stating explicitly
- [ ] 2. Architecture diagram and explanation, including PHP
- [ ] 3. Docker Compose guide and environment setup
- [ ] 4. CI/CD evidence for all three workflows
- [ ] 5. AWS and Ansible proof
- [ ] 6. Link to the final paper PDF and target journal

## Suggested order

1. **Repo basics:** connect this folder to Git, create `develop`, add `dataset/`, rename `backend/` to `ml-service/`
2. **PHP:** Composer, PHPUnit, PHPStan, then login and records with a database
3. **Frontend:** default to the PHP API, add login and records pages, add ESLint
4. **Compose:** `.env.example`, image tags, network, port 80
5. **CI:** the three workflows; get them green and take screenshots
6. **EC2:** deploy, lock down the Security Group, take screenshots
7. **Ansible:** run twice against the final containers, save output
8. **Paper and README:** add the DevOps section with real deployment details, compile, add evidence

## Checked on 21 Dec 2026

| Check | Result |
|---|---|
| `docker compose ps` | 3 of 3 healthy |
| Health URLs, direct and through Nginx | All HTTP 200 |
| PHP tests | 50 passed, 0 failed |
| Python tests | 42 passed, 4 skipped |
| `htop` in containers | Missing from all 3 |

Not checked: GitHub (branches, workflow runs), the AWS account, the UI in a browser, frontend tests, and a clean image rebuild.

## Log

- **21 Dec 2026:** First audit; created this file.
