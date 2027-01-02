# Eureqa TypeScript - Discover equations of motion with symbolic regression

Find an equation of motion that fits your measurements. Eureqa uses symbolic regression to compare formulas by prediction error and complexity. Run it in Node.js or a browser, then check the fit on a new experiment.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/eureqa-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/eureqa-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notice](NOTICE)

<a id="discover-a-pendulums-equation-of-motion"></a>

## Quick start

Fit an equation to a [motor-driven pendulum](examples/pendulum.mjs) by running these commands from the repository root.

```sh
npm ci
npm run demo
```

Eureqa estimates angular acceleration from 801 [measurements](examples/pendulum.csv) taken over eight seconds. It prints the best fit first, followed by a table of candidate models.

```text
dω/dt = 2.5026369 * torque - 13.073316 * sin(theta) - 0.15015795 * omega rad/s²
```

The three terms describe motor torque, gravity and damping. See the [experiment notes](reference/README.md) for predictions on new trajectories.

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `eureqa-ts`.

Use `node dist/cli.js fit examples/pendulum.csv --inputs theta,omega,torque --derivative omega --time time --json` to fit angular acceleration. Save the JSON if you want to reuse the selected equation with `predict`.

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `eureqa-ts`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `eureqa-ts` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/eureqa-ts" --version
```

## Guides

[Fit your own data](GUIDE.md#fit-your-own-measurements) · [Find a conserved quantity](GUIDE.md#find-a-conserved-quantity) · [Install a local build](GUIDE.md#install-a-local-build) · [Research background](GUIDE.md#research-background)
