import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  // Git-ignored folders that hold JavaScript this project did not write:
  // the form checker's Python environment ships matplotlib's web backend
  // (mpl.js fails no-this-alias), and `jest --coverage` writes report scripts.
  globalIgnores(["form/.venv/**", "coverage/**"]),
]);

export default eslintConfig;
