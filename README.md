# Who Labels Matters: hate-speech classification and annotator bias

[![Backend CI](https://github.com/232069shuja/devops-lab/actions/workflows/backend-ci.yml/badge.svg)](https://github.com/232069shuja/devops-lab/actions/workflows/backend-ci.yml)
[![Frontend CI](https://github.com/232069shuja/devops-lab/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/232069shuja/devops-lab/actions/workflows/frontend-ci.yml)
[![E2E gate](https://github.com/232069shuja/devops-lab/actions/workflows/integration-e2e.yml/badge.svg)](https://github.com/232069shuja/devops-lab/actions/workflows/integration-e2e.yml)

Shuja Ul Rehman (232069), BSSE-F23-A. Semester VII DevOps capstone.

- **Live platform (AWS EC2):** <http://52.65.217.29>, API at [`/api/php/health`](http://52.65.217.29/api/php/health)
- **Static demo (GitHub Pages):** <https://232069shuja.github.io/devops-lab/>
- **Paper:** [`paper/Journal_Manuscript.pdf`](paper/Journal_Manuscript.pdf)

> A research prototype, not a moderation tool. The dataset and some examples contain offensive language.

## 1. Research contribution and dataset

**Problem.** Hate-speech classifiers wrongly flag harmless comments that mention some social groups. Is part of that caused by *who labelled the training data*?

**Base paper.** Khan (2023), *Determination of toxic comments and unintended model bias minimization using Deep learning approach*, [arXiv:2311.04789](https://arxiv.org/abs/2311.04789).

**Novel contribution.** We train the same models on labels from liberal and from conservative annotators, compare the gap with random annotator splits of the same sizes, and test whether giving both groups equal weight removes it.

**Dataset.** [Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) (UC Berkeley D-Lab, CC BY 4.0): 39,565 comments, 135,556 ratings, 7,912 annotators. A documented 2,000-comment sample is in [`dataset/`](dataset/README.md).

| Mean of 5 runs | Logistic regression | BERT |
|---|---|---|
| Accuracy | 0.781 | 0.812 |
| ROC AUC | 0.846 | 0.883 |
| Final bias score (higher is better) | 0.838 | 0.881 |

**Main finding.** Models trained on conservative annotators' labels flag about 6 to 7 points more benign comments about white people and Christians, for both model families. Random splits show no such gap. Details: [`research/RESULTS.md`](research/RESULTS.md), [`research/RESULTS_annotator.md`](research/RESULTS_annotator.md).

## 2. Architecture

```mermaid
flowchart LR
  B[Browser] -->|port 80| F[Angular UI<br/>Nginx]
  subgraph margin-net [Docker bridge network]
    F -->|/api/php/| P[PHP API<br/>Apache, Composer]
    P -->|POST /predict, /probe| M[Python model service<br/>Flask, gunicorn]
    P -->|users, sessions, records| D[(MariaDB)]
  end
```

- **Angular** calls the PHP API through Nginx at the same address, so normal use needs no CORS. Other origins must be listed in `CORS_ORIGINS`.
- **PHP** owns accounts, sessions, saved readings and validation, and sends inference to the model service. If that service is down, logistic regression falls back to a PHP scorer. Each result's `scored_by` field says which ran.
- **Python** serves the research model. The Python, PHP and TypeScript scorers are all tested against scikit-learn's own outputs.

| Folder | Contents |
|---|---|
| [`backend-php/`](backend-php/README.md) | PHP API, PHPUnit tests, PHPStan |
| `ml-service/` | Python model service |
| [`frontend/`](frontend/README.md) | Angular UI |
| [`dataset/`](dataset/README.md) | Sample, data dictionary, preprocessing |
| `research/`, `model/` | Training and analysis code, exported model |
| [`ansible/`](ansible/README.md) | Inventory and monitoring playbook |
| `e2e/` | Playwright integration and E2E tests |
| [`paper/`](paper/README.md) | LaTeX source and compiled manuscript |
| `docs/` | Saved evidence and screenshots |

## 3. Run it

**Docker Compose** (needs Docker with Compose v2.17 or later)

```bash
cp .env.example .env            # then set DB_PASSWORD and DB_ROOT_PASSWORD
docker compose up -d --build
docker compose ps               # four services, all healthy
```

Open <http://localhost:8080>. Images are tagged `margin-notes/<service>:v1.0.0` and `:latest`; change `APP_VERSION` for a new version. Every setting is described in [`.env.example`](.env.example).

**Without Docker** (PHP 8.3, Composer, Python 3.12, Node 24, a MariaDB or MySQL database)

```bash
pip install -r ml-service/requirements.txt && python ml-service/app.py          # port 5000
cd backend-php && composer install                                              # set DB_* and ML_SERVICE_URL=http://127.0.0.1:5000
php bin/migrate.php && php -S 127.0.0.1:8081 -t public public/index.php         # port 8081
cd frontend && npm ci && npm start                                              # port 4200, proxies /api/php
```

**Tests**

```bash
cd backend-php && composer lint && composer stan && composer test
cd frontend && npm run lint && npm run typecheck && npm test
python -m pytest ml-service/tests
cd e2e && npm ci && npx playwright install chromium && PHP_URL=http://localhost:8081 npx playwright test
```

## 4. CI/CD

| Workflow | Runs when | Does |
|---|---|---|
| [`backend-ci.yml`](.github/workflows/backend-ci.yml) | `backend-php/` or the model changes | Composer, `php -l`, PHPStan, PHPUnit, build artifact |
| [`frontend-ci.yml`](.github/workflows/frontend-ci.yml) | `frontend/` or the model changes | `npm ci`, ESLint, type check, unit tests, production build |
| [`ml-service-ci.yml`](.github/workflows/ml-service-ci.yml) | `ml-service/` or the model changes | pytest |
| [`integration-e2e.yml`](.github/workflows/integration-e2e.yml) | Every push to `main` or `develop`, and pull requests | Starts all containers, runs E2E and outage tests, then deploys from `main` |

Path filters keep failures separate: a PHP failure never marks the frontend. The deploy jobs need the E2E job, so a failed assertion blocks them. GitHub Pages deploys automatically. The EC2 job stays off until `EC2_HOST` and its secrets are set, because GitHub's runners cannot pass the SSH rule; EC2 is updated over SSH from the administrator's machine.

| Backend | Frontend | E2E gate |
|---|---|---|
| ![Backend CI passing](docs/images/ci-backend-ci.png) | ![Frontend CI passing](docs/images/ci-frontend-ci.png) | ![E2E gate passing](docs/images/ci-integration-e2e.png) |

## 5. AWS EC2 and Ansible

One `t3.small` (2 vCPU, 2 GB, 20 GB encrypted gp3) running Ubuntu 24.04 in Sydney (`ap-southeast-2`).

| Inbound port | Source | Purpose |
|---|---|---|
| 80 | Anywhere | Web UI and API |
| 22 | Administrator's address only | SSH |

| Live bias probe on EC2 | Saved readings on EC2 |
|---|---|
| ![Probe page](docs/images/ui-probe.png) | ![Saved readings](docs/images/ui-saved.png) |

- Instance and security group: [`docs/evidence/ec2-instance-and-security-group.txt`](docs/evidence/ec2-instance-and-security-group.txt)
- Containers on EC2: [`docs/evidence/ec2-docker-compose-ps.txt`](docs/evidence/ec2-docker-compose-ps.txt)
- Response time and memory: [`docs/evidence/ec2-performance.txt`](docs/evidence/ec2-performance.txt)
- Ansible, two runs on EC2, the second with `changed=0`: [`docs/evidence/ansible-run-ec2.txt`](docs/evidence/ansible-run-ec2.txt)

**Deploy your own.** On an Ubuntu server with Docker: clone this repository, create `.env` with `WEB_PORT=80`, then run `docker compose up -d --build --wait`. The site uses plain HTTP, so do not reuse a real password on it. The public IP changes if the instance is stopped and started.

## 6. Manuscript

[**Read the paper (PDF)**](paper/Journal_Manuscript.pdf) · [LaTeX source](paper/ieee/paper.tex) · [references](paper/ieee/references.bib)

Prepared in the IEEE journal format (`IEEEtran`) with *IEEE Transactions on Computational Social Systems* as the target. It has not been submitted.

> S. Ul Rehman, "Who Labels Matters: Annotator Ideology and Identity-Term False Positives in Hate-Speech Classifiers," 2026, unpublished manuscript.

## Ethics and licence of the data

Labels reflect the views of the people who gave them, and a high score means resemblance to comments they called hateful, not proof that a text is. Measuring Hate Speech is used under CC BY 4.0 (Kennedy et al., [arXiv:2009.10277](https://arxiv.org/abs/2009.10277)).
