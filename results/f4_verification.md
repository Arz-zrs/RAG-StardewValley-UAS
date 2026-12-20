# F4 — Ground Truth Verification Against Pinned Wiki Revision

Verified against `data/raw/*.json` (ingested 2026-12-19 / 2026-12-20).

| id | Claim to verify | Expected source | `wiki_revision` | Matched wiki evidence | Status |
|---|---|---|---|---|---|
| 3 | Pumpkin Soup = Pumpkin + Milk; recipe source | Cooking | `195432` | `Ingredients: Pumpkin (1) Milk (1), Recipe Source(s): Robin (Mail - 7+ )` (corrected from Farming Level 7) | ✍️ |
| 6 | Banana Sapling: 5 Magma Caps from Island Trader; fruit sells 150g (base) | Banana | `188827` | Banana page (`revid 188827`): Sapling 5 Magma Caps at Island Trader; base sell 150g | ✅ |
| 10 | Field Snack energy and health | Crafting | `195392` | `Name: Field Snack, Ingredients: Acorn (1) Maple Seed (1) Pine Cone (1), Energy: 45, Health: 18` (corrected from 20 Health) | ✍️ |
| 11 | Catfish: River or Secret Woods, Spring/Fall (and Summer in Secret Woods), 6am–12am, rainy | Fish | `195502` | Fish page (`revid 195502`): Catfish table row (rowspan/colspan fix applied in `chunk.py`) | ✅ |
| 14 | Iron Ore: Floors 40–79 vs 41–79 wording | The Mines | `195766` | `Item: Iron Ore (1-5), 0-39: 0%, 40-79: 4.62%` | ✅ |
| 17 | Fried Egg: 1 Egg; 50 Energy and 22 Health | Cooking | `195432` | `Name: Fried Egg, Ingredients: Egg (1), Energy / Health: 50 22` | ✅ |
| 25 | Coffee Bean: Traveling Cart price 2,500g; base sell 15g | Coffee Bean | `193175` | Coffee Bean page (`revid 193175`): Traveling Cart 2,500g; base sell 15g | ✅ |
