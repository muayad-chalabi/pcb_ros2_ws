# Visual Prompts Object Management Guide

## Keyboard Shortcuts

| Key | Action | Description |
|-----|--------|-------------|
| `n` | Rename | Change an object's label |
| `m` | Merge | Combine multiple objects into one |
| `d` | Delete | Remove an object completely |
| `r` | Reset ROI | Clear selected region |
| `q` | Quit | Exit application |

---

## Merge Behavior Explained

### What Happens When Merging?

When you merge objects (e.g., `object-1`, `object-2`, `object-3` → `component`):

**Images:**
- ✅ **ALL images are KEPT** as multiple examples of the same class
- Images are renamed with the new label (first gets clean name, others get numbered suffixes)

**Bounding Boxes:**
- All bounding boxes from all merged objects are preserved
- They all get assigned to the same class ID

**Benefits:**
- Multiple visual examples improve detection accuracy
- YOLO-E can learn from different angles/lighting of the same object

**Example:**

```
BEFORE MERGE:
├── object-1.jpg (class 0, bbox: [100,100,200,200])
├── object-2.jpg (class 1, bbox: [300,300,400,400])  
└── object-3.jpg (class 2, bbox: [500,500,600,600])

AFTER: merge object-1, object-2, object-3 → "component"
├── component.jpg (renamed from object-1.jpg)
├── component_1.jpg (renamed from object-2.jpg)  ✅ KEPT!
└── component_2.jpg (renamed from object-3.jpg)  ✅ KEPT!

All 3 bboxes now have:
- class ID: 0
- label: "component"
```

### Why Keep All Images?

YOLO-E supports **multiple visual examples per class**. Having multiple reference images:
- Improves detection robustness
- Handles different viewing angles
- Works better with varying lighting conditions
- Increases overall accuracy

---

## Operation Details

### Rename (`n`)
- Updates label in metadata
- Renames image file on disk
- Preserves bbox and class ID

### Merge (`m`)
- Keeps first image, deletes others
- Combines all bboxes under one class
- Renumbers class IDs sequentially

### Delete (`d`)
- Removes image file
- Removes bbox from metadata
- Renumbers remaining class IDs
- **Requires confirmation** (y/n)

---

## Metadata Structure

`visual_prompts/prompts_metadata.json`:
```json
{
  "bboxes": [
    [x1, y1, x2, y2],  // First object's bbox
    [x1, y1, x2, y2]   // Second object's bbox
  ],
  "cls": [0, 1],        // Class IDs
  "labels": ["PCB", "component"]
}
```

All operations automatically update this file to maintain persistence between runs.
