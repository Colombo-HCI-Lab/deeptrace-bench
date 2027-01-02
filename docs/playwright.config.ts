import { defineConfig } from "@playwright/test";

const baseURL = "http://127.0.0.1:4587/deeptrace-bench/";
export default defineConfig({
  testDir: "tests",
  use: { baseURL },
  webServer: {
    command: "npm run preview -- --host 127.0.0.1 --port 4587 --ignore-lock",
    url: baseURL + "results/",
  },
});
