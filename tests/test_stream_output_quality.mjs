import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const root = new URL("../", import.meta.url);
const source = readFileSync(new URL("js/h3_stream_output_quality.js", root), "utf8");
let extension;
runInNewContext(source.replace(/^import .*;\s*/, ""), {
    app: { registerExtension: (registered) => { extension = registered; } },
});

for (const [file, name] of [
    ["NEW - Music Video.json", "MiniMaxH3StreamLiveMusicVideoToVHS"],
    ["NEW - AV Extension.json", "MiniMaxH3StreamLiveExtensionAVToVHS"],
]) {
    const workflow = JSON.parse(readFileSync(new URL(`example_workflows/${file}`, root), "utf8"));
    const legacy = workflow.nodes.find((node) => node.type === name);
    const defaults = { ...legacy.widgets_values_named, prores_type: "422 HQ" };
    let oldCallbackValue;

    class Node {
        constructor() {
            this.widgets = Object.entries(defaults).map(([name, value]) => ({ name, value }));
            this.widget("pix_fmt").callback = (value) => { oldCallbackValue = value; };
            this.widgets.push({ name: "Update inputs", serialize: false });
            this.onNodeCreated();
        }

        widget(name) {
            return this.widgets.find((widget) => widget.name === name);
        }

        configure({ widgets_values, widgets_values_named }) {
            this.widgets.filter((w) => w.serialize !== false).forEach((w, index) => {
                w.value = widgets_values_named?.[w.name] ?? widgets_values?.[index] ?? w.value;
            });
        }

        changeFormat(value) {
            const format = this.widget("pix_fmt");
            format.value = value;
            format.callback(value);
        }

        visibleQuality() {
            return this.widgets.filter((w) => !w.hidden && ["crf", "prores_type"].includes(w.name))
                .map((w) => w.name);
        }

        save() {
            return this.widgets.filter((w) => w.serialize !== false).map((w) => w.value);
        }
    }

    extension.beforeRegisterNodeDef(Node, {
        name, input: { optional: { prores_type: [[], { default: "422 HQ" }] } },
    });

    const node = new Node();
    const profileIndex = node.widgets.findIndex((w) => w.name === "prores_type");
    assert.equal(node.widgets[profileIndex - 1].name, "crf");
    assert.deepEqual(node.visibleQuality(), ["crf"]);

    // Exercise a legacy positional workflow with non-default settings.
    const saved = legacy.widgets_values.slice();
    saved[profileIndex - 1] = 29;
    saved.splice(profileIndex, 3, true, false, false);
    node.configure({ widgets_values: saved });
    assert.equal(node.widget("crf").value, 29);
    assert.equal(node.widget("save_metadata").value, true);
    assert.equal(node.widget("trim_to_audio").value, false);
    assert.equal(node.widget("save_output").value, false);

    node.changeFormat("ProRes");
    assert.equal(oldCallbackValue, "ProRes");
    assert.deepEqual(node.visibleQuality(), ["prores_type"]);
    assert.equal(node.widget("prores_type").label, "ProRes profile");
    assert.equal(node.widget("prores_type").value, "422 HQ");
    node.widget("prores_type").value = "4444 XQ";
    node.changeFormat("lossless_ffv1");
    assert.deepEqual(node.visibleQuality(), []);

    const reopened = new Node();
    reopened.configure({ widgets_values: node.save() });
    assert.deepEqual(reopened.visibleQuality(), []);
    reopened.changeFormat("yuv420p10le");
    assert.deepEqual(reopened.visibleQuality(), ["crf"]);
    assert.equal(reopened.widget("crf").value, 29);
    reopened.changeFormat("ProRes");
    assert.deepEqual(reopened.visibleQuality(), ["prores_type"]);
    assert.equal(reopened.widget("prores_type").value, "4444 XQ");

    const namedLegacy = new Node();
    namedLegacy.configure({
        ...legacy, widgets_values_named: { ...legacy.widgets_values_named, pix_fmt: "lossless_ffv1" },
    });
    assert.deepEqual(namedLegacy.visibleQuality(), []);
    assert.equal(namedLegacy.widget("trim_to_audio").value, legacy.widgets_values_named.trim_to_audio);
}
