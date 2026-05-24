"""Build the demo heterogeneous graph.

Nodes: ingredient, flavour, nutrient, process, cuisine.
Edges from ingredient: has_flavour, contains, prepared_by, belongs_to.

A handful of novel proteins (mycoprotein-X, precision-casein, microalgae-Y)
get the feature-modality edges but no cuisine edge, so they can be
evaluated cold-start later on.

The cuisine assignments below are my own judgement calls. There is no
canonical "halloumi belongs to middle_eastern, not greek/cypriot" — the
point of the labels is just to give the supervised head something to learn
against. The cold-start evaluation doesn't depend on them being
objectively correct, only on them being consistent with the flavour /
nutrient / process profiles each ingredient also carries.
"""

from dataclasses import dataclass, field

NODE_TYPES = ["ingredient", "flavour", "nutrient", "process", "cuisine"]

INGREDIENT_CUISINE = [
    ("tofu",            "japanese"),
    ("tempeh",          "indonesian"),
    ("seitan",          "chinese"),
    ("miso",            "japanese"),
    ("paneer",          "indian"),
    ("ricotta",         "italian"),
    ("mozzarella",      "italian"),
    ("halloumi",        "middle_eastern"),
    ("feta",            "middle_eastern"),
    ("hummus",          "middle_eastern"),
    ("lentil",          "indian"),
    ("chickpea",        "middle_eastern"),
    ("black_bean",      "mexican"),
    ("pinto_bean",      "mexican"),
    ("egg",             "american"),
    ("chicken",         "american"),
    ("beef",            "american"),
    ("salmon",          "japanese"),
    ("nori",            "japanese"),
    ("kimchi",          "korean"),
    ("gochujang",       "korean"),
    ("yogurt",          "indian"),
    ("ghee",            "indian"),
    ("olive_oil",       "italian"),
    ("tahini",          "middle_eastern"),
]

NOVEL_PROTEINS = ["mycoprotein-X", "precision-casein", "microalgae-Y"]

FLAVOURS = [
    "glutamate", "inosinate", "methional", "hexanal", "diacetyl",
    "vanillin", "limonene", "linalool", "eugenol", "guaiacol",
    "furaneol", "maltol", "pyrazines", "geosmin", "sulfides",
    "lactic_acid", "acetic_acid", "indole", "skatole", "trimethylamine",
]

NUTRIENTS = [
    "protein", "fat_saturated", "fat_unsaturated", "fibre", "iron",
    "calcium", "b12", "omega3", "carbohydrate", "sodium",
]

PROCESSES = [
    "frying", "steaming", "grilling", "baking", "fermentation",
    "smoking", "boiling", "raw", "curing", "roasting",
]

ING_FLAVOUR = {
    "tofu":              ["glutamate", "methional"],
    "tempeh":            ["glutamate", "pyrazines", "lactic_acid"],
    "seitan":            ["glutamate", "methional"],
    "miso":              ["glutamate", "lactic_acid", "pyrazines"],
    "paneer":            ["diacetyl", "lactic_acid"],
    "ricotta":           ["diacetyl", "lactic_acid"],
    "mozzarella":        ["diacetyl", "lactic_acid"],
    "halloumi":          ["diacetyl", "lactic_acid"],
    "feta":              ["diacetyl", "lactic_acid", "acetic_acid"],
    "hummus":            ["sulfides", "lactic_acid"],
    "lentil":            ["pyrazines", "geosmin"],
    "chickpea":          ["pyrazines", "geosmin"],
    "black_bean":        ["pyrazines", "geosmin"],
    "pinto_bean":        ["pyrazines", "geosmin"],
    "egg":               ["sulfides", "methional"],
    "chicken":           ["methional", "inosinate", "pyrazines"],
    "beef":              ["methional", "inosinate", "indole", "pyrazines"],
    "salmon":            ["trimethylamine", "inosinate", "methional"],
    "nori":              ["glutamate", "trimethylamine"],
    "kimchi":            ["lactic_acid", "sulfides", "acetic_acid"],
    "gochujang":         ["lactic_acid", "sulfides"],
    "yogurt":            ["diacetyl", "lactic_acid"],
    "ghee":              ["diacetyl", "furaneol"],
    "olive_oil":         ["hexanal", "limonene"],
    "tahini":            ["pyrazines", "sulfides"],
    "mycoprotein-X":     ["glutamate", "pyrazines", "methional"],
    "precision-casein":  ["diacetyl", "lactic_acid"],
    "microalgae-Y":      ["trimethylamine", "geosmin", "glutamate"],
}

ING_NUTRIENT = {
    "tofu":              ["protein", "calcium", "fat_unsaturated"],
    "tempeh":            ["protein", "fibre"],
    "seitan":            ["protein"],
    "miso":              ["protein", "sodium"],
    "paneer":            ["protein", "calcium", "fat_saturated"],
    "ricotta":           ["protein", "calcium", "fat_saturated"],
    "mozzarella":        ["protein", "calcium", "fat_saturated"],
    "halloumi":          ["protein", "calcium", "fat_saturated", "sodium"],
    "feta":              ["protein", "calcium", "fat_saturated", "sodium"],
    "hummus":            ["protein", "fibre", "fat_unsaturated"],
    "lentil":            ["protein", "fibre", "iron"],
    "chickpea":          ["protein", "fibre", "iron"],
    "black_bean":        ["protein", "fibre", "iron"],
    "pinto_bean":        ["protein", "fibre", "iron"],
    "egg":               ["protein", "fat_saturated", "b12"],
    "chicken":           ["protein", "fat_unsaturated", "b12"],
    "beef":              ["protein", "fat_saturated", "iron", "b12"],
    "salmon":            ["protein", "fat_unsaturated", "omega3", "b12"],
    "nori":              ["protein", "iron", "b12"],
    "kimchi":            ["fibre", "sodium"],
    "gochujang":         ["carbohydrate", "sodium"],
    "yogurt":            ["protein", "calcium", "fat_saturated"],
    "ghee":              ["fat_saturated"],
    "olive_oil":         ["fat_unsaturated"],
    "tahini":            ["protein", "fat_unsaturated", "calcium"],
    "mycoprotein-X":     ["protein", "fibre"],
    "precision-casein":  ["protein", "calcium"],
    "microalgae-Y":      ["protein", "omega3", "iron"],
}

ING_PROCESS = {
    "tofu":              ["frying", "steaming", "raw"],
    "tempeh":            ["frying", "fermentation", "grilling"],
    "seitan":            ["frying", "boiling", "grilling"],
    "miso":              ["fermentation", "boiling"],
    "paneer":            ["frying", "grilling"],
    "ricotta":           ["baking", "raw"],
    "mozzarella":        ["baking", "raw"],
    "halloumi":          ["grilling", "frying"],
    "feta":              ["raw", "curing"],
    "hummus":            ["raw"],
    "lentil":            ["boiling", "steaming"],
    "chickpea":          ["boiling", "roasting"],
    "black_bean":        ["boiling", "frying"],
    "pinto_bean":        ["boiling", "frying"],
    "egg":               ["frying", "boiling", "baking"],
    "chicken":           ["roasting", "grilling", "frying"],
    "beef":              ["grilling", "roasting", "smoking"],
    "salmon":            ["grilling", "raw", "smoking"],
    "nori":              ["raw", "roasting"],
    "kimchi":            ["fermentation", "raw"],
    "gochujang":         ["fermentation"],
    "yogurt":            ["fermentation", "raw"],
    "ghee":              ["frying"],
    "olive_oil":         ["raw", "frying"],
    "tahini":            ["raw"],
    "mycoprotein-X":     ["frying", "grilling", "baking"],
    "precision-casein":  ["raw", "baking"],
    "microalgae-Y":      ["raw", "baking"],
}


@dataclass
class HeteroGraph:
    node_id: dict = field(default_factory=dict)
    node_name: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    novel_ingredients: list = field(default_factory=list)

    def n(self, t):
        return len(self.node_name[t])

    def add_node(self, t, name):
        if name in self.node_id.setdefault(t, {}):
            return self.node_id[t][name]
        idx = len(self.node_id[t])
        self.node_id[t][name] = idx
        self.node_name.setdefault(t, []).append(name)
        return idx

    def add_edge(self, st, rel, dt, s, d):
        self.edges.setdefault((st, rel, dt), []).append((s, d))


def build_graph():
    g = HeteroGraph()

    for f in FLAVOURS:
        g.add_node("flavour", f)
    for n in NUTRIENTS:
        g.add_node("nutrient", n)
    for p in PROCESSES:
        g.add_node("process", p)

    for ing, cuisine in INGREDIENT_CUISINE:
        i = g.add_node("ingredient", ing)
        c = g.add_node("cuisine", cuisine)
        g.add_edge("ingredient", "belongs_to", "cuisine", i, c)

    for ing in NOVEL_PROTEINS:
        g.add_node("ingredient", ing)
        g.novel_ingredients.append(ing)

    for ing, flavs in ING_FLAVOUR.items():
        i = g.node_id["ingredient"][ing]
        for f in flavs:
            fi = g.node_id["flavour"][f]
            g.add_edge("ingredient", "has_flavour", "flavour", i, fi)

    for ing, nuts in ING_NUTRIENT.items():
        i = g.node_id["ingredient"][ing]
        for n in nuts:
            ni = g.node_id["nutrient"][n]
            g.add_edge("ingredient", "contains", "nutrient", i, ni)

    for ing, procs in ING_PROCESS.items():
        i = g.node_id["ingredient"][ing]
        for p in procs:
            pi = g.node_id["process"][p]
            g.add_edge("ingredient", "prepared_by", "process", i, pi)

    return g


def summarise(g):
    n_nodes = sum(g.n(t) for t in NODE_TYPES)
    n_edges = sum(len(v) for v in g.edges.values())
    return f"{len(NODE_TYPES)} node types, {len(g.edges)} edge types, {n_nodes} nodes, {n_edges} edges"


if __name__ == "__main__":
    g = build_graph()
    print("heterogeneous graph:", summarise(g))
    for t in NODE_TYPES:
        print(f"  {t:12s}  n={g.n(t):3d}")
    for et, edges in g.edges.items():
        print(f"  {et[0]:10s} -{et[1]:12s}-> {et[2]:8s}  m={len(edges)}")
