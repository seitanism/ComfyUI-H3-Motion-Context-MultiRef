import { app } from "../../scripts/app.js";

// H3 Latent 0 Attention: head_chunks sits right after blocks. A workflow saved before it was added has `enabled` in
// that slot, so its values are put back on the right settings by name, and head_chunks starts at 0 (auto).
const BEFORE_HEAD_CHUNKS = ["balance", "block_mode", "blocks", "enabled", "attention_group"];

app.registerExtension({
    name: "h3.Latent0Attention.layout",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3Latent0Attention") return;
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure?.apply(this, arguments);
            const v = info?.widgets_values;
            if (Array.isArray(v) && typeof v[3] === "boolean") {
                const saved = { head_chunks: 0, attention_group: "context group" };
                BEFORE_HEAD_CHUNKS.forEach((name, i) => { if (i < v.length) saved[name] = v[i]; });
                for (const w of this.widgets || []) if (w.name in saved) w.value = saved[w.name];
            }
            return r;
        };
    },
});
