// Local Graphviz WASM adapter; portable native dot is preferred when available.
const [modulePath, inputPath, outputPath] = Deno.args;
const mod = await import(new URL(`file:///${modulePath.replaceAll('\\', '/')}`));
const svg = await mod.graphviz().layout(Deno.readTextFileSync(inputPath).replaceAll('\r\n', '\n'), 'svg', 'dot');
Deno.writeTextFileSync(outputPath, svg);
