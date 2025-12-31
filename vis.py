from graphviz import Digraph
from rdflib import URIRef, Literal
from rdflib.namespace import RDF


EX_BASE = "http://projetextract.org/"


def visualiser_rdf_graphviz(g, output_file="graph_rdf"):
    """
    - Nœuds ressources : ex:Alice, ex:City, ...
    - Littéraux : Alice, Karim, ...
    - Prédicats : ex:livesIn, ex:hasName, rdf:type
    - Bloc Namespaces en bas de l'image (comme RDF Grapher)
    """
    dot = Digraph(comment="RDF Graph")
    dot.attr("graph", rankdir="LR")
    dot.attr("node", fontname="Helvetica")
    dot.attr("edge", fontname="Helvetica")

    node_ids = {}

    def get_node_id(term):
        if term not in node_ids:
            node_ids[term] = f"n{len(node_ids)}"
        return node_ids[term]

    for s, p, o in g:
        s_id = get_node_id(s)
        o_id = get_node_id(o)

    
        if isinstance(s, URIRef):
            s_label = _to_curie(str(s))
            dot.node(s_id, s_label, shape="ellipse", color="blue")
        else:
            dot.node(s_id, str(s), shape="ellipse")

  
        if isinstance(o, URIRef):
            o_label = _to_curie(str(o))
            dot.node(o_id, o_label, shape="ellipse", color="blue")
        elif isinstance(o, Literal):
            dot.node(o_id, str(o), shape="box")
        else:
            dot.node(o_id, str(o))

    
        if p == RDF.type:
            edge_label = "rdf:type"
        else:
            edge_label = _to_curie(str(p))
        dot.edge(s_id, o_id, label=edge_label)

    ns_text = "Namespaces:\\nex: http://projetextract.org/"
    dot.node(
        "namespaces_info",
        ns_text,
        shape="plaintext",
        fontsize="10"
    )
    dot.attr("graph")             
    dot.body.append("{ rank=bottom; namespaces_info;}")

    dot.render(output_file, format="png", cleanup=True)
    print(f"Graphviz exporté dans {output_file}.png")


def _to_curie(uri: str) -> str:
    """
    Transforme http://projetextract.org/Alice -> ex:Alice
    Pour les autres vocabulaires, garde seulement le fragment final.
    """
    if uri.startswith(EX_BASE):
        local = uri[len(EX_BASE):]
        return f"ex:{local}"

    if "#" in uri:
        return uri.split("#")[-1]
    if "/" in uri:
        return uri.rstrip("/").split("/")[-1]
    return uri
