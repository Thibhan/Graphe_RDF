
from rdflib import Graph, URIRef, Namespace, BNode, Literal
#BNode =  Blank Node

# utilsation de technique de deep-learning pour transformer le texte en rdf

class RDFTriplet:
    def __init__(self, sujet, predicat, objet):
        self.__sujet = sujet
        self.__predicat = predicat
        self.__objet = objet

    # verifier que le sujet est un ressourse qui doit etre reprenste par un URI
    # verifier que le prédicat estune spécification réutilisée et identifiée par URI de  la relation
    # verifier que l' objet est  une ressource ou constante à laquelle le sujet est lié. elle peut etre un uri ou un litteral

    def _valider_sujet(self, sujet):
        """
        Vérifie que le sujet est une ressource (URI ou BNode).
        Ne peut pas être un Literal.
        """
        if isinstance(sujet, (URIRef, BNode)):
            return sujet
        elif isinstance(sujet, str):
            # Convertir string en URIRef
            return self._string_vers_uri(sujet)
        else:
            raise TypeError(
                f"Sujet invalide : doit être URIRef ou BNode, pas {type(sujet).__name__}"
            )

    def _valider_predicat(self, predicat):
        """
        Vérifie que le prédicat est une URI de relation.
        Ne peut être ni Literal ni BNode.
        """
        if isinstance(predicat, URIRef):
            return predicat
        elif isinstance(predicat, str):
            # Convertir string en URIRef
            return self._string_vers_uri(predicat)
        else:
            raise TypeError(
                f"Prédicat invalide : doit être URIRef uniquement, pas {type(predicat).__name__}"
            )

    def _valider_objet(self, objet):
        """
        Vérifie que l'objet est soit une ressource (URI/BNode) soit un Literal.
        Détection automatique du type.
        """
        # Déjà un type RDFLib valide
        if isinstance(objet, (URIRef, BNode, Literal)):
            return objet

        # Détection automatique selon le type Python
        if isinstance(objet, str):
            # Si ressemble à une URI → URIRef
            if self._est_uri(objet):
                return self._string_vers_uri(objet)
            # Sinon → Literal
            else:
                return Literal(objet)

        # Types primitifs → Literal
        elif isinstance(objet, (int, float, bool)):
            return Literal(objet)

        else:
            raise TypeError(
                f"Objet invalide : type {type(objet).__name__} non supporté"
            )

    def _est_uri(self, string):
        """
        Détermine si une string doit être traitée comme URI ou Literal.
        """
        # Commence par http:// ou https://
        if string.startswith('http://') or string.startswith('https://'):
            return True

        # Contient un préfixe de namespace (ex: "ex:Alice")
        if ':' in string and not string.startswith('"'):
            # Vérifier que c'est bien un préfixe court (pas un chemin Windows)
            prefix = string.split(':')[0]
            if len(prefix) <= 10 and prefix.isalnum():
                return True

        # Par défaut : c'est un Literal
        return False

    def _string_vers_uri(self, string):
        """Convertit une string en URIRef valide."""
        if string.startswith('http://') or string.startswith('https://'):
            return URIRef(string)
        else:
            # Suppose que c'est un nom court à préfixer
            return URIRef(string)

    # Getters
    def get_sujet(self):
        return self.__sujet

    def get_predicat(self):
        return self.__predicat

    def get_objet(self):
        return self.__objet

    def as_tuple(self):
        """Retourne le triplet sous forme de tuple pour RDFLib."""
        return (self.__sujet, self.__predicat, self.__objet)

    def est_objet_literal(self):
        """Vérifie si l'objet est un Literal."""
        return isinstance(self.__objet, Literal)

    def est_objet_uri(self):
        """Vérifie si l'objet est une ressource URI."""
        return isinstance(self.__objet, URIRef)

    def __repr__(self):
        """Représentation lisible du triplet."""
        return f"RDFTriplet({self.__sujet}, {self.__predicat}, {self.__objet})"

    def __str__(self):
        """Format N-Triples pour affichage."""
        s = f"<{self.__sujet}>" if isinstance(self.__sujet, URIRef) else str(self.__sujet)
        p = f"<{self.__predicat}>"

        if isinstance(self.__objet, Literal):
            o = f'"{self.__objet}"'
        else:
            o = f"<{self.__objet}>"

        return f"{s} {p} {o} ."