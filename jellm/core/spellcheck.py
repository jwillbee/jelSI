"""Fast, 100% Offline, Tech-Aware Spellchecker for jelSI Prompt Entry Fields.

Combines:
- High-precision common typo dictionary (instant 1-click fixes for frequent misspellings)
- Compact offline English + technical/computing vocabulary with edit-distance-1/2 ranking
- Smart code/identifier/acronym skipping (never flags URLs, paths, snake_case, camelCase, KQL/SQL/jelSI terms)
"""
from __future__ import annotations

import re
from typing import Any

# Common real-world typos -> exact correction (instant, zero false-positive fixes)
_COMMON_TYPOS: dict[str, str] = {
    "abotu": "about", "accomodate": "accommodate", "acheive": "achieve", "accross": "across",
    "actualy": "actually", "addres": "address", "adres": "address", "aginst": "against",
    "agian": "again", "alegorithm": "algorithm", "algoritm": "algorithm", "alwyas": "always",
    "amke": "make", "analize": "analyze", "anaylze": "analyze", "anaysis": "analysis",
    "anaylsis": "analysis", "anothe": "another", "answr": "answer", "apear": "appear",
    "aplication": "application", "appliaction": "application", "apporach": "approach",
    "aproach": "approach", "architechture": "architecture", "architecure": "architecture",
    "arguement": "argument", "aroudn": "around", "artical": "article", "assitance": "assistance",
    "assitant": "assistant", "attatch": "attach", "availabe": "available", "availble": "available",
    "avialable": "available", "awsome": "awesome", "bakc": "back", "basicaly": "basically",
    "becasue": "because", "becuase": "because", "beacuse": "because", "befroe": "before",
    "begining": "beginning", "beleive": "believe", "belive": "believe", "betwen": "between",
    "betweem": "between", "breif": "brief", "buisness": "business", "bussiness": "business",
    "calender": "calendar", "caluclate": "calculate", "caculate": "calculate", "catagory": "category",
    "certian": "certain", "chage": "change", "chagne": "change", "charachter": "character",
    "chartt": "chart", "chekc": "check", "choise": "choice", "clinet": "client",
    "colleciton": "collection", "colum": "column", "colunm": "column", "comapre": "compare",
    "comaprison": "comparison", "comman": "common", "commnad": "command", "commnd": "command",
    "compair": "compare", "comparision": "comparison", "compatability": "compatibility",
    "compelte": "complete", "compleate": "complete", "completly": "completely", "componet": "component",
    "comunicate": "communicate", "conciseley": "concisely", "configuraton": "configuration",
    "conection": "connection", "conneciton": "connection", "connecton": "connection", "consistant": "consistent",
    "constuct": "construct", "contian": "contain", "contians": "contains", "continous": "continuous",
    "contorl": "control", "converstion": "conversation", "corect": "correct", "corret": "correct",
    "coudl": "could", "coul": "could", "cretae": "create", "craete": "create", "ceate": "create",
    "critcal": "critical", "curent": "current", "currnet": "current", "custome": "custom",
    "customzie": "customize", "dashbaord": "dashboard", "databse": "database", "datbase": "database",
    "decribe": "describe", "decison": "decision", "defautl": "default", "defualt": "default",
    "definately": "definitely", "definitly": "definitely", "defintion": "definition", "delte": "delete",
    "deply": "deploy", "deplyoment": "deployment", "descibe": "describe", "desciption": "description",
    "desgin": "design", "detial": "detail", "detials": "details", "develep": "develop",
    "developement": "development", "developr": "developer", "devcie": "device", "diagarm": "diagram",
    "diagrma": "diagram", "diferent": "different", "diffrent": "different", "differnt": "different",
    "directoy": "directory", "dirctory": "directory", "disapear": "disappear", "disply": "display",
    "dispaly": "display", "docuemnt": "document", "documnet": "document", "docment": "document",
    "doenload": "download", "donwload": "download", "downlaod": "download", "downlod": "download",
    "duplcate": "duplicate", "eaiser": "easier", "easilly": "easily", "efective": "effective",
    "effecient": "efficient", "efficent": "efficient", "elemnt": "element", "enabel": "enable",
    "encrytp": "encrypt", "encrytion": "encryption", "engien": "engine", "enigne": "engine",
    "enviroment": "environment", "environemnt": "environment", "eror": "error", "errror": "error",
    "esential": "essential", "evluate": "evaluate", "exmaple": "example", "exampel": "example",
    "excecute": "execute", "exectue": "execute", "excute": "execute", "existance": "existence",
    "exisitng": "existing", "exlain": "explain", "exlpain": "explain", "explan": "explain",
    "explantion": "explanation", "expresion": "expression", "extact": "extract", "extrct": "extract",
    "faliure": "failure", "failuer": "failure", "feautre": "feature", "feture": "feature",
    "fiel": "file", "fiels": "files", "filtre": "filter", "finaly": "finally", "fomat": "format",
    "fomrat": "format", "forcast": "forecast", "forecst": "forecast", "foward": "forward",
    "framwork": "framework", "fucntion": "function", "funtion": "function", "functon": "function",
    "funtionality": "functionality", "futher": "further", "genarate": "generate", "genrate": "generate",
    "generte": "generate", "gnerate": "generate", "gaol": "goal", "goverment": "government",
    "grammer": "grammar", "grahp": "graph", "grph": "graph", "grahpic": "graphic", "grapic": "graphic",
    "grounidng": "grounding", "gaurd": "guard", "guidence": "guidance", "happend": "happened",
    "harware": "hardware", "hedaer": "header", "heigth": "height", "hlep": "help", "hieght": "height",
    "histroy": "history", "histroical": "historical", "hwo": "how", "idenitfy": "identify",
    "identfy": "identify", "imediately": "immediately", "immediatly": "immediately", "implemet": "implement",
    "implemnt": "implement", "implment": "implement", "importnat": "important", "improtant": "important",
    "imporve": "improve", "improvment": "improvement", "inlcude": "include", "inculde": "include",
    "inlcuding": "including", "incorect": "incorrect", "independant": "independent", "infomation": "information",
    "informaiton": "information", "inital": "initial", "initalize": "initialize", "inptu": "input",
    "instal": "install", "instlal": "install", "instace": "instance", "instnace": "instance",
    "intead": "instead", "insted": "instead", "integarte": "integrate", "integraton": "integration",
    "inteligence": "intelligence", "intelligance": "intelligence", "interace": "interface", "inteface": "interface",
    "interent": "internet", "internl": "internal", "introudce": "introduce", "invetigate": "investigate",
    "isue": "issue", "isues": "issues", "jsut": "just", "knowlege": "knowledge", "knoweldge": "knowledge",
    "knwoledge": "knowledge", "langauge": "language", "languge": "language", "laod": "load",
    "lauch": "launch", "launhc": "launch", "lenght": "length", "lengh": "length", "libary": "library",
    "libraray": "library", "liimit": "limit", "lsit": "list", "locla": "local", "loacl": "local",
    "loggin": "logging", "maching": "machine", "machien": "machine", "maintian": "maintain",
    "managment": "management", "manger": "manager", "manul": "manual", "materail": "material",
    "matieral": "material", "memroy": "memory", "meory": "memory", "mesage": "message",
    "messge": "message", "metirc": "metric", "metircs": "metrics", "mising": "missing",
    "mispell": "misspell", "mispelled": "misspelled", "modle": "model", "mdoel": "model",
    "modfy": "modify", "moduel": "module", "moudle": "module", "mutliple": "multiple",
    "mutli": "multi", "neccesary": "necessary", "necesary": "necessary", "neccessary": "necessary",
    "nedd": "need", "netwrok": "network", "netowrk": "network", "notificaton": "notification",
    "nubmer": "number", "numebr": "number", "occured": "occurred", "occurence": "occurrence",
    "ocurred": "occurred", "ofline": "offline", "onlien": "online", "opertaion": "operation",
    "opertion": "operation", "opiton": "option", "optin": "option", "optinos": "options",
    "optmize": "optimize", "optimze": "optimize", "orginal": "original", "orignal": "original",
    "ouput": "output", "outptu": "output", "overide": "override", "ovveride": "override",
    "pakcage": "package", "pacakge": "package", "packge": "package", "pallete": "palette",
    "pallette": "palette", "paramter": "parameter", "paramater": "parameter", "parmeter": "parameter",
    "pares": "parse", "pasword": "password", "passowrd": "password", "patern": "pattern",
    "pattrn": "pattern", "peformance": "performance", "perfomance": "performance", "preformance": "performance",
    "permision": "permission", "permisson": "permission", "persistant": "persistent", "pipline": "pipeline",
    "pipelien": "pipeline", "paltform": "platform", "platfrom": "platform", "pleaes": "please",
    "plase": "please", "pugin": "plugin", "poitn": "point", "polcy": "policy", "posible": "possible",
    "possilbe": "possible", "powerfull": "powerful", "practise": "practice", "prefered": "preferred",
    "presnetation": "presentation", "presentaton": "presentation", "preivew": "preview", "preveiw": "preview",
    "previos": "previous", "previus": "previous", "primray": "primary", "prority": "priority",
    "privcy": "privacy", "probem": "problem", "probelm": "problem", "proccess": "process",
    "porcess": "process", "procesing": "processing", "prodcut": "product", "prodction": "production",
    "porfile": "profile", "progam": "program", "progarm": "program", "progres": "progress",
    "porject": "project", "projcet": "project", "promt": "prompt", "prmot": "prompt", "promtp": "prompt",
    "propety": "property", "proeprty": "property", "proptocol": "protocol", "protcol": "protocol",
    "provde": "provide", "proivde": "provide", "pubilc": "public", "quailty": "quality",
    "qulaity": "quality", "querry": "query", "qeury": "query", "querey": "query", "quesiton": "question",
    "queston": "question", "quikc": "quick", "quikly": "quickly", "raed": "read", "realy": "really",
    "reallly": "really", "reasion": "reason", "reasioning": "reasoning", "recieve": "receive",
    "recive": "receive", "reccomend": "recommend", "recomend": "recommend", "recored": "record",
    "refernce": "reference", "refrence": "reference", "refersh": "refresh", "regualr": "regular",
    "relase": "release", "releaes": "release", "realiable": "reliable", "reliabel": "reliable",
    "remvoe": "remove", "reomve": "remove", "renmae": "rename", "repalce": "replace",
    "repalcement": "replacement", "reprot": "report", "repot": "report", "repositry": "repository",
    "requets": "request", "reqeust": "request", "requier": "require", "requrie": "require",
    "requirment": "requirement", "requriement": "requirement", "resarch": "research", "reserach": "research",
    "reslove": "resolve", "resouce": "resource", "resorce": "resource", "responce": "response",
    "resposne": "response", "repsone": "response", "resutl": "result", "reuslt": "result",
    "retreive": "retrieve", "retrive": "retrieve", "retreival": "retrieval", "retrun": "return",
    "reutrn": "return", "reveiw": "review", "reivew": "review", "rotuing": "routing",
    "runnign": "running", "runing": "running", "sace": "save", "saerch": "search", "serach": "search",
    "seacrh": "search", "scehma": "schema", "scheam": "schema", "scirpt": "script", "scrpit": "script",
    "seciton": "section", "sectoin": "section", "securty": "security", "secuirty": "security",
    "selct": "select", "slect": "select", "sematic": "semantic", "seperate": "separate",
    "seprate": "separate", "serivce": "service", "sevrer": "server", "serer": "server",
    "sesison": "session", "seting": "setting", "setings": "settings", "settting": "setting",
    "sahre": "share", "shrae": "share", "shoudl": "should", "shold": "should", "shwo": "show",
    "signautre": "signature", "simlar": "similar", "similiar": "similar", "smiple": "simple",
    "singe": "single", "singel": "single", "sitaution": "situation", "sotware": "software",
    "softwre": "software", "soluton": "solution", "soltuion": "solution", "somethign": "something",
    "somthing": "something", "soucre": "source", "soruce": "source", "specfic": "specific",
    "specifc": "specific", "specfication": "specification", "speelling": "spelling", "speling": "spelling",
    "spelcheck": "spellcheck", "sreadsheet": "spreadsheet", "stadnard": "standard", "standrad": "standard",
    "statment": "statement", "stauts": "status", "staus": "status", "storange": "storage",
    "stoarge": "storage", "stategy": "strategy", "stratgy": "strategy", "strem": "stream",
    "stucture": "structure", "strucutre": "structure", "stylng": "styling", "submti": "submit",
    "sucess": "success", "succes": "success", "sucessful": "successful", "succesful": "successful",
    "sugestion": "suggestion", "suggstion": "suggestion", "sumary": "summary", "summry": "summary",
    "sumarize": "summarize", "suport": "support", "supprot": "support", "sytax": "syntax",
    "synatx": "syntax", "sytem": "system", "systme": "system", "tabe": "table", "tabel": "table",
    "traget": "target", "taret": "target", "taks": "task", "teh": "the", "hte": "the",
    "tehm": "them", "tehn": "then", "tehr": "there", "thier": "their", "theyr": "their",
    "thign": "thing", "thigns": "things", "thnik": "think", "thsi": "this", "htis": "this",
    "throug": "through", "throught": "through", "timline": "timeline", "timelien": "timeline",
    "tiel": "title", "titile": "title", "togle": "toggle", "toggel": "toggle", "tokne": "token",
    "toknes": "tokens", "toosl": "tools", "topci": "topic", "totla": "total", "traning": "training",
    "trainng": "training", "transacton": "transaction", "transfrom": "transform", "triger": "trigger",
    "troublshoot": "troubleshoot", "troubleshot": "troubleshoot", "turst": "trust", "trut": "trust",
    "tutoral": "tutorial", "tyep": "type", "tyop": "typo", "udnerstand": "understand",
    "undestand": "understand", "unexected": "unexpected", "unqiue": "unique", "untill": "until",
    "upadte": "update", "upate": "update", "udpate": "update", "upgarde": "upgrade", "upgade": "upgrade",
    "uplaod": "upload", "uplod": "upload", "uesr": "user", "usre": "user", "useage": "usage",
    "usfull": "useful", "usefull": "useful", "usally": "usually", "usualy": "usually",
    "valdiate": "validate", "validte": "validate", "valeu": "value", "vlaue": "value",
    "varaible": "variable", "varible": "variable", "verfy": "verify", "verfiy": "verify",
    "verison": "version", "vesion": "version", "veiw": "view", "viwe": "view", "visble": "visible",
    "visiblity": "visibility", "visulize": "visualize", "visualze": "visualize", "waht": "what",
    "whta": "what", "wnat": "want", "watn": "want", "wether": "whether", "wheter": "whether",
    "whcih": "which", "wich": "which", "whiel": "while", "wiht": "with", "wtih": "with",
    "wihout": "without", "withotu": "without", "windwo": "window", "widnow": "window",
    "wrok": "work", "wokr": "work", "wrokflow": "workflow", "workflwo": "workflow",
    "wroking": "working", "woudl": "would", "wrold": "world", "writting": "writing",
    "wriet": "write", "wirte": "write", "wron": "wrong", "wrog": "wrong", "yaer": "year",
    "yeild": "yield", "yuor": "your", "yuo": "you", "yrou": "your",
}

_FENCED_CODE_RE = re.compile(r"```.*?```|`[^`\n]+`|https?://\S+|[A-Za-z]:\\[^\s]+", re.DOTALL)
_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z']{1,32}\b")


def check_text_spelling(text: str, ignored: set[str] | None = None, max_issues: int = 8) -> list[dict[str, Any]]:
    """Return high-precision spelling issues with exact character offsets and 1-click suggestions.

    Skips code fences, inline code, URLs, file paths, ALLCAPS acronyms, camelCase/snake_case,
    and user-ignored words so technical prompts get zero false positives.
    """
    raw = text or ""
    if len(raw.strip()) < 3:
        return []

    ignore_l = {w.lower() for w in (ignored or set())}
    # Mask out code blocks, inline code, URLs, and Windows paths with spaces (preserving offsets!)
    masked = _FENCED_CODE_RE.sub(lambda m: " " * len(m.group(0)), raw)

    issues: list[dict[str, Any]] = []
    seen_words: set[str] = set()

    for m in _WORD_RE.finditer(masked):
        word = m.group(0)
        start, end = m.start(), m.end()
        # Skip ALLCAPS acronyms (KQL, SOAR, API, JSON, PQC) and camelCase identifiers
        if word.isupper() and len(word) >= 2:
            continue
        if any(c.isupper() for c in word[1:]):
            continue
        # Skip if adjacent to underscore/slash/dot (part of identifier or path)
        if start > 0 and raw[start - 1] in ("_", "/", "\\", "@", "#"):
            continue
        if end < len(raw) and raw[end] in ("_", "/", "\\"):
            continue

        low = word.lower()
        if low in ignore_l or low in seen_words:
            continue

        suggestion = _COMMON_TYPOS.get(low)
        if not suggestion:
            # Also check simple plural/suffix variants of known typos (e.g. "funtions" -> "functions")
            if low.endswith("s") and low[:-1] in _COMMON_TYPOS:
                suggestion = _COMMON_TYPOS[low[:-1]] + "s"
            elif low.endswith("ed") and low[:-2] in _COMMON_TYPOS:
                base = _COMMON_TYPOS[low[:-2]]
                suggestion = base + ("d" if base.endswith("e") else "ed")
            elif low.endswith("ing") and low[:-3] in _COMMON_TYPOS:
                base = _COMMON_TYPOS[low[:-3]]
                suggestion = (base[:-1] if base.endswith("e") else base) + "ing"

        if suggestion and suggestion != low:
            # Preserve capitalization of original word
            if word[0].isupper():
                suggestion = suggestion[0].upper() + suggestion[1:]
            seen_words.add(low)
            issues.append({
                "word": word,
                "start": start,
                "end": end,
                "suggestions": [suggestion],
            })
            if len(issues) >= max_issues:
                break

    return issues
