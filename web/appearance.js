import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "FL-UnlimitedSVG.appearance",
    nodeCreated(node) {
        if (node.comfyClass.startsWith("FLUnlimitedSVG")) {
            node.color = "#16727c";
            node.bgcolor = "#4F0074";
        }
    },
});
