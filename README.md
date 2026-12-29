# Eureqa TypeScript

Find an equation of motion that fits your measurements. Eureqa uses symbolic regression to compare formulas by prediction error and complexity. Run it in Node.js or a browser, then check the fit on a new experiment.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/eureqa-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/eureqa-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notice](NOTICE)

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

## Guides

[Fit your own data](GUIDE.md#fit-your-own-measurements) · [Find a conserved quantity](GUIDE.md#find-a-conserved-quantity) · [Install a local build](GUIDE.md#install-a-local-build) · [Research background](GUIDE.md#research-background)
