# Capstone progress

Tracks this project against *DevOps_Lab_SemesterVII_Project_Final.pdf* (5 modules, 20% each) and Sir's paper revision notes of 20 Dec 2026.

- **Last updated:** 21 Dec 2026, release v1.0.0
- **Deadline in the brief:** 19 Dec 2026, 11:59 PM (passed; confirm late submission with the instructor)
- **Live:** <http://52.65.217.29>

## Module 1: Source control and separate CI

- [x] Monorepo with `main`, `develop` and `feature/*` branches
- [x] `dataset/`: 2,000-comment sample, data dictionary, preprocessing script
- [x] `backend-ci.yml`: Composer, `php -l`, PHPStan, PHPUnit, build artifact
- [x] `frontend-ci.yml`: `npm ci`, ESLint, type check, unit tests, production build
- [x] Failure isolation through path filters
- [x] Screenshots of green runs

## Module 2: Containers

- [x] Dockerfile and `.dockerignore` for each service; multi-stage where it helps
- [x] Images tagged `v1.0.0` and `latest`
- [x] Settings in `.env`, documented in `.env.example`
- [x] `compose.yaml`: four services on a named bridge network, one command

## Module 3: Integration and E2E gate

- [x] Angular uses the PHP API through Nginx; CORS restricted to listed origins
- [x] Registration, login, saved records with list and details, research inference
- [x] `integration-e2e.yml`: full stack, browser and API tests, model-service outage test
- [x] GitHub Pages deploys only after the gate passes

## Module 4: AWS EC2

- [x] Ubuntu 24.04 `t3.small` in Sydney, SSH key access, Docker and Compose
- [x] Security group: 80 public, 22 from the administrator's address only
- [x] Public site and API checked with the E2E suite
- [ ] Optional: HTTPS (needs a domain) and an Elastic IP (the address changes if the instance stops)
- [ ] Optional: automatic EC2 deployment from GitHub (job is written, switched off)

## Module 5: Ansible and paper

- [x] Playbook run on EC2; the second run reports `changed=0` for all four containers
- [x] IEEE journal format, compiled PDF, separate `references.bib`, Overleaf project
- [x] "System Architecture, DevOps Pipeline and Reproducibility" section

### Sir's revision notes

| Request | Status |
|---|---|
| Introduction of 800 to 1000 words with problem, gap, motivation, contributions | Done (about 855) |
| Diagram of the complete research framework | Done (Fig. 1) |
| Related Work of 1200 to 1800 words, and how this work differs | Done (about 1,240, plus the table) |
| Comparative literature table as Table 1 | Done |
| Abstract of 200 to 250 words: problem, previous solutions, solution, results as statements | Done (about 220) |
| "Limitations and Future Work" heading | Done (Section 8) |
| DevOps pipeline under a logical heading | Done (Section 6) |
| Anything after the point where the forwarded message was cut off | **Not seen** |

## Still needs a person

- [ ] Send the rest of Sir's message, if there is more
- [ ] Read the cited papers. The 15 new references were checked against arXiv records and abstracts only
- [ ] Confirm the affiliation line and the target journal
- [ ] Stop or terminate the EC2 instance after grading, so it does not cost money
