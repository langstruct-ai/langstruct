import { readdir, readFile, writeFile, mkdir } from 'node:fs/promises';
import { extname, relative, resolve } from 'node:path';

const distDirectory = resolve('dist');
const serverDirectory = resolve(distDirectory, 'server');

const contentTypes = {
  '.css': 'text/css; charset=utf-8',
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.pf_filter': 'application/octet-stream',
  '.pf_fragment': 'application/octet-stream',
  '.pf_index': 'application/octet-stream',
  '.pf_meta': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.txt': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
  '.xml': 'application/xml; charset=utf-8',
};

async function collectFiles(directory) {
  const files = [];

  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const absolutePath = resolve(directory, entry.name);

    if (absolutePath === serverDirectory) continue;

    if (entry.isDirectory()) {
      files.push(...await collectFiles(absolutePath));
    } else if (entry.isFile()) {
      files.push(absolutePath);
    }
  }

  return files;
}

const assets = {};

for (const absolutePath of await collectFiles(distDirectory)) {
  const assetPath = relative(distDirectory, absolutePath).replaceAll('\\', '/');
  const contents = await readFile(absolutePath);

  assets[assetPath] = {
    body: contents.toString('base64'),
    contentType: contentTypes[extname(assetPath)] ?? 'application/octet-stream',
  };
}

const worker = `const assets = ${JSON.stringify(assets)};

function findAsset(pathname) {
  let path;

  try {
    path = decodeURIComponent(pathname).replace(/^\\/+/, '');
  } catch {
    return null;
  }

  if (!path || path.endsWith('/')) path += 'index.html';
  if (assets[path]) return path;
  if (assets[\`${'${path}'}/index.html\`]) return \`${'${path}'}/index.html\`;

  return null;
}

function decodeBody(encoded) {
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return bytes;
}

const worker = {
  async fetch(request) {
    const url = new URL(request.url);
    const assetPath = findAsset(url.pathname);
    const resolvedPath = assetPath ?? '404.html';
    const asset = assets[resolvedPath];

    if (!asset) return new Response('Not found', { status: 404 });

    const headers = new Headers({
      'Content-Type': asset.contentType,
      'X-Content-Type-Options': 'nosniff',
    });

    if (resolvedPath.startsWith('_astro/')) {
      headers.set('Cache-Control', 'public, max-age=31536000, immutable');
    } else if (resolvedPath.endsWith('.html')) {
      headers.set('Cache-Control', 'no-cache');
    } else {
      headers.set('Cache-Control', 'public, max-age=3600');
    }

    return new Response(request.method === 'HEAD' ? null : decodeBody(asset.body), {
      status: assetPath ? 200 : 404,
      headers,
    });
  },
};

export default worker;
`;

await mkdir(serverDirectory, { recursive: true });
await writeFile(resolve(serverDirectory, 'index.js'), worker);
