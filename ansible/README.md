# Ansible: monitoring tools in every container

`install_monitoring.yml` installs and verifies `curl`, `htop` and `procps` in all four running containers
(`mn-ml`, `mn-php`, `mn-db`, `mn-frontend`), then checks each HTTP service. `inventory.ini` groups them by package
manager (apt or apk). Tasks use `raw`, because the containers do not all ship Python; each one checks what is already
installed first, so a second run reports `changed=0`.

Start the stack (`docker compose up -d`), then:

**Linux, WSL or EC2**

```bash
sudo apt-get install -y pipx && pipx install --include-deps ansible
cd ansible && ansible-playbook install_monitoring.yml
```

**Windows, with only Docker Desktop** (the control node is a container; run from the repository root)

```powershell
docker run --rm -v /var/run/docker.sock:/var/run/docker.sock -v "${PWD}/ansible:/ansible:ro" -w /ansible -e ANSIBLE_CONFIG=/ansible/ansible.cfg docker:cli sh -c "apk add -q ansible && ansible-playbook install_monitoring.yml"
```

Packages live in the running container, so run the playbook again after containers are recreated.
Saved output of two consecutive runs: [`docs/evidence/ansible-run.txt`](../docs/evidence/ansible-run.txt).
