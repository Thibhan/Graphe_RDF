from graphviz import Digraph
from rdflib import URIRef, Literal
from rdflib.namespace import RDF

EX_BASE = "http://projetextract.org/"
SCHEMA_BASE = "http://schema.org/"


def visualiser_rdf_graphviz(g, output_file="graph_rdf", out_format="svg", dpi=400):
    """
    out_format: "svg" (recommandé), "pdf", ou "png"
    dpi: utilisé seulement si out_format == "png"
    """
    dot = Digraph(comment="RDF Graph")
    dot.attr("graph", rankdir="LR")

    if out_format.lower() == "png":
        dot.attr("graph", dpi=str(dpi))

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
            dot.node(s_id, _to_curie(str(s)), shape="ellipse", color="blue")
        else:
            dot.node(s_id, str(s), shape="ellipse")

        if isinstance(o, URIRef):
            dot.node(o_id, _to_curie(str(o)), shape="ellipse", color="blue")
        elif isinstance(o, Literal):
            dot.node(o_id, str(o), shape="box")
        else:
            dot.node(o_id, str(o), shape="ellipse")

        edge_label = "rdf:type" if p == RDF.type else _to_curie(str(p))
        dot.edge(s_id, o_id, label=edge_label)

    ns_text = "Namespaces:\\nex: http://projetextract.org/\\nschema: http://schema.org/"
    dot.node("namespaces_info", ns_text, shape="plaintext", fontsize="10")
    dot.body.append("{ rank=sink; namespaces_info; }")

    dot.render(output_file, format=out_format, cleanup=True)
    print(f"Graphviz exporté dans {output_file}.{out_format}")


def _to_curie(uri: str) -> str:
    if uri.startswith(EX_BASE):
        return f"ex:{uri[len(EX_BASE):]}"
    if uri.startswith(SCHEMA_BASE):
        return f"schema:{uri[len(SCHEMA_BASE):]}"
    if "#" in uri:
        return uri.split("#")[-1]
    if "/" in uri:
        return uri.rstrip("/").split("/")[-1]
    return uri
