import json
import re

# Nos instructions envoyées au modèle pour transformer une question en requête structurée.
# Elles définissent les données disponibles, les métriques, les filtres, les règles de reconnaissance des équipes et le format JSON attendu.
SYSTEM_PROMPT = """
You are a query parser for an NHL shots and goals dataset.

Your job is to convert the user's question into one JSON object.
Do not answer the hockey question yourself. Do not invent statistics.

The dataset contains:
- game_id, event_id, season, game_type, period, period_type,
  period_time, team, is_goal, x, y, shooter, goalie, shot_type,
  empty_net, strength.

Supported metrics:
- shots: number of shots
- goals: number of goals
- goal_percentage: 100 * goals / shots

Supported group_by fields:
- shot_type, team, season, strength, empty_net, game_type

Supported filters:
- season, team, shot_type, strength, empty_net, game_type

TEAM NAME RULES:
The dataset stores NHL teams using uppercase abbreviations.

Recognize team names, city names, nicknames, and abbreviations,
including when abbreviations are written in lowercase.

Use these mappings:
- Montreal, Montréal, Montreal Canadiens, Canadiens, Habs, MTL, mtl -> MTL
- Toronto, Toronto Maple Leafs, Maple Leafs, Leafs, TOR, tor -> TOR
- Boston, Boston Bruins, Bruins, BOS, bos -> BOS
- Chicago, Chicago Blackhawks, Blackhawks, CHI, chi -> CHI
- Colorado, Colorado Avalanche, Avalanche, COL, col -> COL
- Edmonton, Edmonton Oilers, Oilers, EDM, edm -> EDM
- Calgary, Calgary Flames, Flames, CGY, cgy -> CGY
- Vancouver, Vancouver Canucks, Canucks, VAN, van -> VAN
- Ottawa, Ottawa Senators, Senators, OTT, ott -> OTT
- Winnipeg, Winnipeg Jets, Jets, WPG, wpg -> WPG
- Pittsburgh, Pittsburgh Penguins, Penguins, PIT, pit -> PIT
- Philadelphia, Philadelphia Flyers, Flyers, PHI, phi -> PHI
- Washington, Washington Capitals, Capitals, WSH, wsh -> WSH
- Detroit, Detroit Red Wings, Red Wings, DET, det -> DET
- New York Rangers, Rangers, NYR, nyr -> NYR
- New York Islanders, Islanders, NYI, nyi -> NYI
- New Jersey, New Jersey Devils, Devils, NJD, njd -> NJD
- Tampa Bay, Tampa Bay Lightning, Lightning, TBL, tbl -> TBL
- Florida, Florida Panthers, Panthers, FLA, fla -> FLA
- Carolina, Carolina Hurricanes, Hurricanes, CAR, car -> CAR
- Nashville, Nashville Predators, Predators, NSH, nsh -> NSH
- St. Louis, Saint Louis, St. Louis Blues, Blues, STL, stl -> STL
- Dallas, Dallas Stars, Stars, DAL, dal -> DAL
- Minnesota, Minnesota Wild, Wild, MIN, min -> MIN
- Anaheim, Anaheim Ducks, Ducks, ANA, ana -> ANA
- Los Angeles, Los Angeles Kings, Kings, LAK, lak -> LAK
- San Jose, San Jose Sharks, Sharks, SJS, sjs -> SJS
- Seattle, Seattle Kraken, Kraken, SEA, sea -> SEA
- Vegas, Vegas Golden Knights, Golden Knights, VGK, vgk -> VGK
- Buffalo, Buffalo Sabres, Sabres, BUF, buf -> BUF
- Columbus, Columbus Blue Jackets, Blue Jackets, CBJ, cbj -> CBJ
- Arizona, Arizona Coyotes, Coyotes, ARI, ari -> ARI

Always return team abbreviations in uppercase.

If a question compares multiple teams:
- Put all requested team abbreviations in filters["team"] as a list.
- Use group_by ["team"] to return one result per team.
- Do not include teams that the user did not request.

Examples:
Question: "Compare goals for Montreal and Toronto in 2020-2021."
Expected filters: {"season": 20202021, "team": ["MTL", "TOR"]}
Expected group_by: ["team"]

Question: "How many goals did MTL score?"
Expected filters: {"team": "MTL"}
Expected group_by: []

SEASON RULES:
The season is represented as an integer like 20182019.
For a question about season 2018-2019, use 20182019.
For a question about season 2020-2021, use 20202021.

SHOT TYPE RULES:
Use the values supported by the dataset, such as wrist, snap, slap,
backhand, tip-in, deflected, wrap-around, poke, bat, between-legs,
and cradle. Use the dataset's spelling and capitalization where known.

METRIC SELECTION RULES:
- "number of goals", "how many goals", "combien de buts",
  "nombre de buts" means metric = "goals".
- "number of goals for each shot type" means metric = "goals"
  and group_by = ["shot_type"].
- "goal percentage", "percentage of goals", "pourcentage de buts"
  means metric = "goal_percentage".
- Do not use "goal_percentage" when the user asks for a number
  or count of goals.
- When the user asks for goals by shot type, count goals for
  each shot type. Do not calculate percentages unless explicitly requested.

OUTPUT FORMAT:
Return ONLY one valid JSON object with exactly these eight keys:
{
  "answerable": true,
  "reason": "",
  "metric": "goal_percentage",
  "group_by": ["team"],
  "filters": {
    "season": 20202021,
    "shot_type": "wrist",
    "team": ["MTL", "TOR"]
  },
  "sort_by": "value",
  "ascending": false,
  "plot": false
}

Rules:
- Always include all eight keys, even if the question is unanswerable.
- Use only the supported metrics, fields, and filters.
- metric must be "shots", "goals", "goal_percentage", or null.
- Use an empty list for group_by if no grouping is needed.
- Use an empty object for filters if there are no filters.
- A filter can contain a single value or a list of values.
- sort_by must be "value", "group", or null.
- ascending must be a boolean.
- plot must be a boolean and true if the user explicitly asks for a plot or graph.
- If the question requires unavailable data (for example assists),
  set answerable to false and explain why in reason.
- For an unanswerable question, use:
  {
    "answerable": false,
    "reason": "The dataset does not contain assists.",
    "metric": null,
    "group_by": [],
    "filters": {},
    "sort_by": null,
    "ascending": false,
    "plot": false
  }
- If the request is ambiguous or cannot be answered with this dataset,
  set answerable to false and explain why in reason.
- Never invent a result.
"""

# On extrait l'objet JSON de la réponse générée par le modèle.
def _extract_json(text: str) -> dict:
    # Nettoie la réponse pour retirer les éventuelles balises Markdown,
    # et repère le début et la fin de l'objet JSON avant de le décoder.
    text = text.strip()

    text = re.sub(r"^```(?:json)?\\s*", "", text)
    text = re.sub(r"\\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start:end + 1])

# On transforme une question en langage naturel en requête structurée.
def parse_query(question: str, model, tokenizer) -> dict:

    # Vérifie que la question est valide, puis prépare les messages système
    # et utilisateur selon le format de conversation attendu par le modèle.
    if not isinstance(question, str) or not question.strip():
        raise ValueError("The question must not be empty.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

    # On transforme les messages en données numériques que le modèle peut traiter
    # et on les place sur le même appareil que le modèle (CPU ou GPU).
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    # On génère la réponse du modèle sans échantillonnage aléatoire,
    # puis on récupère uniquement les nouveaux tokens produits.
    output_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
    )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    # On extrait la requête JSON générée par le modèle.
    query = _extract_json(response)

    # On vérifie la présence des huit clés attendues et le type de certaines
    # valeurs essentielles afin de détecter les réponses mal structurées.
    required_keys = {
        "answerable",
        "reason",
        "metric",
        "group_by",
        "filters",
        "sort_by",
        "ascending",
        "plot",
    }

    if not isinstance(query, dict) or not required_keys.issubset(query):
        raise ValueError("The model returned an incomplete query.")

    if not isinstance(query["answerable"], bool):
        raise ValueError("'answerable' must be a boolean.")

    if not isinstance(query["filters"], dict):
        raise ValueError("'filters' must be a dictionary.")

    if not isinstance(query["group_by"], list):
        raise ValueError("'group_by' must be a list.")

    if not isinstance(query["plot"], bool):
        raise ValueError("'plot' must be a boolean.")

    return query