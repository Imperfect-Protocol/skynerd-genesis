import { defineConfig } from 'vite';
import { standalone } from 'vite-plugin-standalone';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

// Mirrors private-meet's pipeline:
//   vite build                                                    → client bundle in dist/
//   vite build --ssr server/standalone-entry.js --outDir dist/server
//                                                                 → standalone EdgeJS QuickJS server
// The client entry (index.html) loads the tsc web build (build-web/),
// which Vite resolves from the project root and bundles normally.
// `imperfect-graphics` is the sibling workspace library (TypeScript
// source via the `imperfect-graphics` symlink); the alias lets Vite
// bundle it directly with its bundler-style extensionless imports.
export default defineConfig({
  plugins: [
    standalone({
      entry: {
        index: './server/standalone-entry.js',
      },
    }),
    {
      // The trained CSV weights are fetched at startup by the browser;
      // keep them beside the built app as /weights/<file>.csv.
      name: 'copy-weights',
      closeBundle() {
        const source = fileURLToPath(new URL('./weights', import.meta.url));
        const target = fileURLToPath(new URL('./dist/weights', import.meta.url));
        if (fs.existsSync(source)) {
          fs.mkdirSync(path.dirname(target), { recursive: true });
          fs.cpSync(source, target, { recursive: true });
        }
      },
    },
  ],
  // The boot threads share tensor weights through SharedArrayBuffer, so
  // every dev/preview page must be cross-origin isolated.
  server: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  preview: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  worker: {
    format: "es",
  },
  resolve: {
    alias: {
      'imperfect-graphics': fileURLToPath(
        new URL('./imperfect-graphics/src/index.ts', import.meta.url)),
    },
  },
});
