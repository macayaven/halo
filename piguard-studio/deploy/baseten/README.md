# Private PiGuard review deployments on Baseten

Use separate Dedicated Inference deployments for the Architect and controller. Keep both Hugging Face repositories private and stage each snapshot in its matching organization-only BDN volume. The deployment reads the sealed volume at `/mnt/piguard`. It needs no Hugging Face credential at runtime.

Check that the credited Baseten workspace has **Dedicated Inference access for custom models** before transferring weights. A working API key, a successful volume upload and a successful `model push --dry-run` establish different things. Baseten checks the account's custom-model entitlement on the real deployment request. If that request returns `Your account does not support deploying custom models`, retain the sealed volumes and reuse their immutable references when Baseten enables access. [Baseten model push](https://docs.baseten.co/reference/cli/baseten/model#push)

| Role | Served model ID | Hugging Face revision | BDN reference |
| --- | --- | --- | --- |
| `architect` | `macayaven/piguard-architect-clean-v2` | `45055d389f63b728aa80cd2da724f4e97c916346` | `bdn:piguard-review/architect@b3:<digest>` |
| `controller` | `macayaven/piguard-controller-clean-v2` | `41cf4c6acf651dd0a89d18e0d60ba88ef998ebf7` | `bdn:piguard-review/controller@b3:<digest>` |

Before generating the config, verify that each sealed volume contains the files from the pinned revision and the evaluated `chat_template.jinja` at its root. The generator checks the role, namespace, and full 64-character digest, and renders digest references in `@b3:` form. The supplied digest selects the model bytes at runtime. [BDN mounts](https://docs.baseten.co/reference/truss-configuration#bdn)

## Build the two review deployments

The standard Python Truss runs vLLM on one H100 per active role. It uses the competition's Harmony parsers, Python patches and the chat template shipped with the trained weights. The package pins the inference dependencies and validates the template and served model ID at startup. The Python wheel and host image have their own builds. The original competition container is available as a separate deployment option below.

From the Studio checkout, set `ARCHITECT_BDN_REF` and `CONTROLLER_BDN_REF` to the verified volume references. Create the Truss archives in a temporary directory.

```bash
piguard_build=$(mktemp -d)
python3 -m deploy.baseten.fetch_halo_runtime --output "$piguard_build/runtime"
python3 -m deploy.baseten.render_standard_truss architect "$ARCHITECT_BDN_REF" \
  --runtime-assets "$piguard_build/runtime" --truss-dir "$piguard_build/architect"
python3 -m deploy.baseten.render_standard_truss controller "$CONTROLLER_BDN_REF" \
  --runtime-assets "$piguard_build/runtime" --truss-dir "$piguard_build/controller"
```

In the authorized Baseten workspace, push each role to the private `review` environment. Append `--dry-run` to validate a package before creating a deployment. Each role can scale from zero to one replica and scales down after 300 idle seconds. [Baseten model CLI](https://docs.baseten.co/reference/cli/baseten/model#push)

```bash
for role in architect controller; do
  baseten model push --dir "$piguard_build/$role" --environment review \
    --create-environment-if-missing --min-replica 0 --max-replica 1 --scale-down-delay 300
done
```

## Connect Studio and verify a handoff

Use the model and deployment IDs returned for each role. Set `ARCHITECT_VLLM_URL` and `CONTROLLER_VLLM_URL` to their respective `https://model-{model_id}.api.baseten.co/deployment/{deployment_id}/predict` addresses. Resolve `ARCHITECT_VLLM_KEY` and `CONTROLLER_VLLM_KEY` server-side. Studio sends Baseten’s `Api-Key` authorization header. Each cold start loads a checkpoint, so set both role-specific timeouts (`ARCHITECT_LLM_TIMEOUT_S` and `CONTROLLER_LLM_TIMEOUT_S`) to cover startup and inference. Studio defaults to 120 seconds. [Baseten prediction endpoints and timeouts](https://docs.baseten.co/reference/inference-api/overview#predict-endpoints)

1. POST `{"operation":"models"}` to each endpoint. Check that the signed-out request is denied and the authenticated response lists the matching served model ID from the table. The response comes from the running vLLM server.
2. In Workbench, ask the Architect for a project, inspect its verified components and pinout, then open the proposal in Safety Simulation. Verify the Architect model ID and the pinout revision.
3. Select **Generate and simulate**. Check the returned Controller ID, the same pinout revision, the observed behavior and the safety findings. A starter program or an archived replay qualifies neither hosted model.

Run the same handoff from the command line against your private Studio URL. This command makes live inference requests after confirming both specialist routes are configured. It checks the identities reported by the two responses, a verifier call requested by the Architect, and the behavior of the generated motion alarm. The independent simulation checks both the LED and buzzer during quiet, motion and quiet again.

```bash
python3 -m deploy.verify_specialists --studio-url http://127.0.0.1:17866
```

## Organizations with custom-container support

`python3 deploy/baseten/render_config.py ROLE BDN_REF` renders a config for the competition's vLLM container. Use `baseten model push --file` with that file and the same environment and scaling flags. Connect each of these deployments with its `/deployment/{deployment_id}/sync/v1` base URL. Studio uses Bearer authentication and the ordinary OpenAI-compatible `/chat/completions` route for this configuration. [Custom server endpoint mapping](https://docs.baseten.co/development/model/custom-server#endpoint-mapping)
