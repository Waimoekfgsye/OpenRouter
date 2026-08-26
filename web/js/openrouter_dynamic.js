import { app } from "../../scripts/app.js";

// Which nodes get dynamic sockets, what the socket name prefix is, and how
// many the Python side has declared in INPUT_TYPES (must match!).
const DYNAMIC_NODES = {
  OpenRouterChat: { prefix: "context", max: 6 },
  OpenRouterImageGenerate: { prefix: "ref_image", max: 4 },
  OpenRouterVideoGenerate: { prefix: "ref_image", max: 4 },
};

app.registerExtension({
  name: "OpenRouter.DynamicInputs",
  async beforeRegisterNodeDef(nodeType, nodeData, appRef) {
    const config = DYNAMIC_NODES[nodeData.name];
    if (!config) return;
    const { prefix, max } = config;

    // Find the declared type for this prefix from the node's optional inputs.
    const optional = (nodeData.input && nodeData.input.optional) || {};
    const firstKey = `${prefix}_1`;
    const socketType = optional[firstKey] ? optional[firstKey][0] : "*";

    function slotName(i) {
      return `${prefix}_${i}`;
    }

    function currentSlots(node) {
      return node.inputs
        ? node.inputs
            .map((inp, idx) => ({ inp, idx }))
            .filter(({ inp }) => inp.name.startsWith(`${prefix}_`))
        : [];
    }

    // Removes trailing EMPTY slots down to a single spare one, and adds a
    // new empty slot if every existing one is now connected. Never touches
    // a slot that has a live link, so this is safe to re-run at any time -
    // including right after a saved workflow restores its connections.
    function syncSlots(node) {
      let slots = currentSlots(node);

      let changed = true;
      while (changed) {
        changed = false;
        slots = currentSlots(node);
        const empties = slots.filter(({ inp }) => !inp.link);
        if (empties.length > 1) {
          const last = empties[empties.length - 1];
          node.removeInput(last.idx);
          changed = true;
        }
      }

      slots = currentSlots(node);
      const hasEmpty = slots.some(({ inp }) => !inp.link);
      if (!hasEmpty && slots.length < max) {
        node.addInput(slotName(slots.length + 1), socketType);
      }

      node.setSize(node.computeSize());
      node.setDirtyCanvas(true, true);
    }

    function scheduleSync(node) {
      // Defer to the next tick so this runs *after* LiteGraph finishes
      // restoring links when a saved workflow is being loaded, instead of
      // racing it.
      setTimeout(() => syncSlots(node), 0);
    }

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      scheduleSync(this);
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      scheduleSync(this);
      return r;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
      // Re-sync on ANY connection change (input or output side) rather than
      // filtering by the LiteGraph slot-type constant, which isn't worth
      // relying on across frontend versions - syncSlots is cheap and only
      // touches this node's own dynamic sockets either way.
      scheduleSync(this);
      return r;
    };
  },
});
