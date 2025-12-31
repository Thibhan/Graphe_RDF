from rdflib import URIRef, BNode, Literal


class RDFTriplet:
    """
    Représente un triplet RDF (sujet, prédicat, objet) avec validation minimale.
    """

    def __init__(self, sujet, predicat, objet):
        self.__sujet = self._valider_sujet(sujet)
        self.__predicat = self._valider_predicat(predicat)
        self.__objet = self._valider_objet(objet)

    def _valider_sujet(self, sujet):
        if isinstance(sujet, (URIRef, BNode)):
            return sujet
        elif isinstance(sujet, str):
            return self._string_vers_uri(sujet)
        else:
            raise TypeError(
                f"Sujet invalide : doit être URIRef ou BNode, pas {type(sujet).__name__}"
            )

    def _valider_predicat(self, predicat):
        if isinstance(predicat, URIRef):
            return predicat
        elif isinstance(predicat, str):
            return self._string_vers_uri(predicat)
        else:
            raise TypeError(
                f"Prédicat invalide : doit être URIRef uniquement, pas {type(predicat).__name__}"
            )

    def _valider_objet(self, objet):
        if isinstance(objet, (URIRef, BNode, Literal)):
            return objet
        if isinstance(objet, str):
            if self._est_uri(objet):
                return self._string_vers_uri(objet)
            else:
                return Literal(objet)
        elif isinstance(objet, (int, float, bool)):
            return Literal(objet)
        else:
            raise TypeError(
                f"Objet invalide : type {type(objet).__name__} non supporté"
            )

    def _est_uri(self, string: str) -> bool:
        if string.startswith("http://") or string.startswith("https://"):
            return True
        if ":" in string and not string.startswith('"'):
            prefix = string.split(":")[0]
            if len(prefix) <= 10 and prefix.isalnum():
                return True
        return False

    def _string_vers_uri(self, string: str) -> URIRef:
        return URIRef(string)

    # Getters
    def get_sujet(self):
        return self.__sujet

    def get_predicat(self):
        return self.__predicat

    def get_objet(self):
        return self.__objet

    def as_tuple(self):
        return (self.__sujet, self.__predicat, self.__objet)

    def est_objet_literal(self):
        return isinstance(self.__objet, Literal)

    def est_objet_uri(self):
        return isinstance(self.__objet, URIRef)

    def __repr__(self):
        return f"RDFTriplet({self.__sujet}, {self.__predicat}, {self.__objet})"

    def __str__(self):
        s = f"<{self.__sujet}>" if isinstance(self.__sujet, URIRef) else str(self.__sujet)
        p = f"<{self.__predicat}>"
        if isinstance(self.__objet, Literal):
            o = f"\"{self.__objet}\""
        else:
            o = f"<{self.__objet}>"
        return f"{s} {p} {o} ."
