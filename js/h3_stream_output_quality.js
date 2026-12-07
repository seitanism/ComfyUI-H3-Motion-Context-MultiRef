import { app } from "../../scripts/app.js";

const STREAM_NODES = new Set([
    "MiniMaxH3StreamLiveMusicVideoToVHS",
    "MiniMaxH3StreamLiveExtensionAVToVHS",
]);

function qualityWidgets(node) {
    return ["pix_fmt", "crf", "prores_type"].map(
        (name) => node.widgets?.find((widget) => widget.name === name),
    );
}

function updateQualityWidgets(node, crf, profile, format) {
    crf.hidden = format !== "yuv420p" && format !== "yuv420p10le";
    profile.hidden = format !== "ProRes";
    node.setDirtyCanvas?.(true, true);
}

function withProfileSlot(node, info, defaultProfile) {
    const values = info?.widgets_values;
    if (!Array.isArray(values) || Object.hasOwn(info.widgets_values_named ?? {}, "prores_type")) {
        return info;
    }
    const index = node.widgets?.filter((widget) => widget.serialize !== false)
        .findIndex((widget) => widget.name === "prores_type");
    if (index == null || index < 0) return info;

    // Older positional saves have save_metadata, trim_to_audio, and save_output
    // after CRF. Restore those values in their own widgets.
    const saved = values[index];
    if (typeof saved !== "boolean" && !(saved == null && values.length === index + 3)) {
        return info;
    }
    const updated = values.slice();
    updated.splice(index, 0, defaultProfile);
    return { ...info, widgets_values: updated };
}

app.registerExtension({
    name: "H3.StreamOutputQuality",

    beforeRegisterNodeDef(nodeType, nodeData) {
        const defaultProfile = nodeData.input?.optional?.prores_type?.[1]?.default;
        if (!STREAM_NODES.has(nodeData.name) || defaultProfile == null) return;
        const { onNodeCreated, configure } = nodeType.prototype;

        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);
            const [format, crf, profile] = qualityWidgets(this);
            if (!format || !crf || !profile) return result;

            // Use one visual row while keeping independent native widget values.
            const widgets = this.widgets;
            widgets.splice(widgets.indexOf(profile), 1);
            widgets.splice(widgets.indexOf(crf) + 1, 0, profile);
            profile.label = "ProRes profile";
            const callback = format.callback;
            format.callback = (value, ...args) => {
                const result = callback?.call(format, value, ...args);
                updateQualityWidgets(this, crf, profile, value);
                return result;
            };
            updateQualityWidgets(this, crf, profile, format.value);
            return result;
        };

        nodeType.prototype.configure = function (info, ...args) {
            const result = configure.call(this, withProfileSlot(this, info, defaultProfile), ...args);
            const [format, crf, profile] = qualityWidgets(this);
            if (format && crf && profile) updateQualityWidgets(this, crf, profile, format.value);
            return result;
        };
    },
});
