import { app } from "../../scripts/app.js";

// H3 Latent 0 Attention:
// - block_mode = "brightness blocks" greys out the blocks box and shows the brightness blocks in it; "custom blocks"
//   makes the box editable again (with whatever was typed there last).
// - head_chunks sits right after blocks. A workflow saved before it was added has `enabled` in that slot, so its
//   values are put back on the right settings by name, and head_chunks starts at 0 (auto).
const BRIGHTNESS = "31-33, 36-38, 40-41, 44, 47";
const BEFORE_HEAD_CHUNKS = ["balance", "block_mode", "blocks", "enabled", "attention_group"];

app.registerExtension({
    name: "h3.Latent0Attention.layout",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3Latent0Attention") return;

        const get = (node, name) => node.widgets?.find((w) => w.name === name);

        const sync = (node) => {
            const mode = get(node, "block_mode");
            const box = get(node, "blocks");
            if (!mode || !box) return;
            if (mode.value === "brightness blocks") {
                if (box.value !== BRIGHTNESS) node.__h3CustomBlocks = box.value;
                box.value = BRIGHTNESS;
                box.disabled = true;
            } else {
                if (box.disabled && node.__h3CustomBlocks != null) box.value = node.__h3CustomBlocks;
                box.disabled = false;
            }
            node.setDirtyCanvas?.(true, true);
        };

        const hook = (node) => {
            const w = get(node, "block_mode");
            if (!w || w.__h3Hooked) return;
            const prevCb = w.callback;
            w.callback = function () { const out = prevCb?.apply(this, arguments); sync(node); return out; };
            w.__h3Hooked = true;
        };

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            hook(this);
            sync(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure?.apply(this, arguments);
            const v = info?.widgets_values;
            if (Array.isArray(v) && typeof v[3] === "boolean") {
                const saved = { head_chunks: 0, attention_group: "context group" };
                BEFORE_HEAD_CHUNKS.forEach((name, i) => { if (i < v.length) saved[name] = v[i]; });
                for (const w of this.widgets || []) if (w.name in saved) w.value = saved[w.name];
                this.__h3CustomBlocks = null;
            }
            hook(this);
            sync(this);
            return r;
        };
    },
});
