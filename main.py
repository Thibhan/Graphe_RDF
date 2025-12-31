from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF

from Transform_Text_Bruit import annoter_texte
from vis import visualiser_rdf_graphviz

EX = Namespace("http://projetextract.org/")

if __name__ == "__main__":
    texte = (
        """
La semaine dernière à Bruxelles, le ministre français Jean-Claude Dupont a rencontré 
sa homologue allemande Angela Hoffmann ainsi que le diplomate marocain Youssef El-Fassi 
lors d'une conférence sur le climat. Pendant ce temps, à Tokyo, la scientifique 
japonaise Yuki Tanaka présentait ses recherches sur l'intelligence artificielle devant 
un public composé notamment du chercheur américain Robert Williams et de la professeure 
chinoise Li Wei, venue spécialement de Shanghai pour l'occasion.

Le lendemain, Jean-Claude s'est envolé pour New York où il devait retrouver son ancien 
collègue Carlos Mendoza, maintenant établi à Buenos Aires mais de passage aux États-Unis. 
Ensemble, ils ont visité les bureaux de l'ONU et rencontré l'ambassadrice indienne 
Priya Sharma ainsi que le représentant nigérian Chukwuma Okonkwo. 

Angela, de son côté, est retournée à Berlin avant de partir pour Stockholm où l'attendait 
son ami d'enfance Lars Eriksson. Ils ont ensuite pris le train pour Copenhague afin 
d'assister au mariage de leur ancienne camarade d'université, la designer danoise 
Sophie Nielsen, qui épousait le musicien brésilien Paulo Santos, récemment installé 
à Rio de Janeiro.

Youssef El-Fassi, après avoir quitté Bruxelles, a fait escale à Rabat pour rencontrer 
le ministre de l'environnement Ahmed Benali, puis s'est rendu à Dakar où il a organisé 
un sommet avec les représentants de quinze pays africains, dont la ministre sénégalaise 
Fatou Diop, le président ivoirien Mamadou Traoré et l'économiste kenyane Grace Njeri, 
basée à Nairobi mais travaillant souvent à Addis-Abeba.

Pendant ce temps, Yuki Tanaka quittait Tokyo pour Séoul, où elle devait collaborer 
avec le professeur coréen Kim Min-jun sur un projet de robotique. Ils ont ensuite 
été rejoints par l'ingénieure singapourienne Sarah Tan et le développeur australien 
Michael O'Brien, venu de Sydney. Le groupe a décidé de se rendre à Bangalore pour 
rencontrer l'entrepreneur indien Raj Patel, fondateur d'une startup prometteuse.

De retour à Paris, Jean-Claude a organisé un dîner réunissant Robert Williams, 
Li Wei (qui avait quitté Shanghai pour quelques jours), ainsi que la journaliste 
italienne Giulia Rossi, correspondante à Rome mais couvrant l'actualité européenne 
depuis Strasbourg. Étaient également présents le philosophe grec Dimitris Papadopoulos, 
en visite depuis Athènes, et l'artiste portugaise Maria Silva, qui partage son temps 
entre Lisbonne et Barcelone.

Le mois suivant, Carlos Mendoza organisera à Mexico un forum international où sont 
attendus Angela Hoffmann, Priya Sharma, Chukwuma Okonkwo, Grace Njeri, ainsi que 
de nouvelles personnalités : le scientifique russe Dmitri Volkov de Moscou, 
l'activiste canadienne Sophie Tremblay de Montréal, et le médecin égyptien 
Hassan Ibrahim qui exerce au Caire mais enseigne régulièrement à Beyrouth et à Dubaï.
"""
    )

    doc = annoter_texte(texte)

    person_ents = [ent for ent in doc.ents if ent.label_ in ("PER", "PERSON")]
    loc_ents = [ent for ent in doc.ents if ent.label_ in ("LOC", "GPE")]

    print("PERSON:", [(e.text, e.label_) for e in person_ents])
    print("LOC/GPE:", [(e.text, e.label_) for e in loc_ents])

    g = Graph()
    g.bind("ex", EX)

 
    person_uris = {}
    for ent in person_ents:
        name = ent.text.strip()
        uri = EX[name.replace(" ", "_")]
        person_uris[name] = uri
        g.add((uri, RDF.type, EX.Person))
        g.add((uri, EX.hasName, Literal(name)))

    
    city_uris = {}
    for ent in loc_ents:
        name = ent.text.strip()
        uri = EX[name.replace(" ", "_")]
        city_uris[name] = uri
        g.add((uri, RDF.type, EX.City))

    if loc_ents:
        first_city_name = loc_ents[0].text.strip()
        first_city_uri = city_uris[first_city_name]
        for name, uri in person_uris.items():
            g.add((uri, EX.livesIn, first_city_uri))

    print("Graph en Turtle :")
    print(g.serialize(format="turtle"))
    g.serialize("graph.ttl", format="turtle")

    visualiser_rdf_graphviz(g, output_file="graph_rdf")
