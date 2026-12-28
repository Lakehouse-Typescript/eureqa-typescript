# Eureqa TypeScript — Symbolic regression for equations of motion

Find equations that fit experimental data in Node.js or a browser. Compare formulas by prediction error and complexity, then test how well they describe a new experiment.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/eureqa-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/eureqa-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notice](NOTICE)

<a id="discover-a-pendulums-equation-of-motion"></a>

## Quick start

Run the [pendulum example](examples/pendulum.mjs) from this checkout.

```sh
npm ci
npm run demo
```

The example estimates acceleration from eight seconds of [measurements](examples/pendulum.csv). It prints a fitted equation for angular acceleration and a table of candidate models.

```text
dω/dt = 2.5026369 * torque - 13.073316 * sin(theta) - 0.15015795 * omega rad/s²
```

The three terms describe motor torque, gravity and damping. See the [experiment notes](reference/README.md) for predictions on new trajectories.

## Guides

[Fit your own data](GUIDE.md#fit-your-own-measurements) · [Find a conserved quantity](GUIDE.md#find-a-conserved-quantity) · [Install a local build](GUIDE.md#install-a-local-build) · [Research background](GUIDE.md#research-background)
