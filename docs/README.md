|     |     |     |     | Consignes |     |     | générales |
| --- | --- | --- | --- | --------- | --- | --- | --------- |
Le projet consiste à étudier un problème lié aux bases de données NoSQL et à proposer une approche permettant
d’y répondre. Cette approche peut être nouvelle ou s’appuyer sur une méthode existante qu’il est pertinent
d’adapter ou d’améliorer. Le travail doit être évalué expérimentalement : l’objectif est de comprendre ce que
l’approche apporte, dans quelles conditions elle fonctionne et quelles sont ses limites.
| 1. Démarche |             | attendue |             |           |          |     |            |
| ----------- | ----------- | -------- | ----------- | --------- | -------- | --- | ---------- |
| Le travail  | doit suivre | les      | étapes      | suivantes | :        |     |            |
| 1. Préciser | le problème |          | et formuler | une       | question | de  | recherche. |
2. Réaliser un état de l’art ciblé pour comprendre les approches existantes et leurs limites.
3. Concevoir une approche pour répondre au problème : proposer une solution, ou adapter et améliorer une
| approche | existante |     | lorsque | cela est | pertinent. |     |     |
| -------- | --------- | --- | ------- | -------- | ---------- | --- | --- |
4. Définir un protocole expérimental permettant d’évaluer l’approche proposée.
| 5. Implémenter |     | l’approche | et  | les éléments | nécessaires |     | à son évaluation. |
| -------------- | --- | ---------- | --- | ------------ | ----------- | --- | ----------------- |
6. Comparer les résultats à une ou plusieurs références pertinentes, lorsque cela est possible.
7. Analyser les résultats, expliquer les observations et identifier les limites de l’approche.
| 2. État | de l’art | et  | approche |     | proposée |     |     |
| ------- | -------- | --- | -------- | --- | -------- | --- | --- |
L’état de l’art doit être proportionné à la durée du projet. Il permet de comprendre le problème, de présenter les
solutions existantes et d’identifier leurs principes, leurs avantages et leurs limites.
L’approche proposée doit être décrite clairement : quel est son principe, comment fonctionne-t-elle, et en quoi
répond-elle au problème étudié? Si elle s’appuie sur une méthode existante, précisez ce qui est conservé, adapté
| ou amélioré,       | et pourquoi     |                   | ces           | changements | sont            | pertinents.   |                  |
| ------------------ | --------------- | ----------------- | ------------- | ----------- | --------------- | ------------- | ---------------- |
| — Quelles          | approches       | existent          |               | déjà et     | à quel problème |               | répondent-elles? |
| — Quelles          | sont            | leurs hypothèses, |               | leurs       | avantages       | et            | leurs limites?   |
| — Quel             | est le principe |                   | de l’approche |             | proposée?       |               |                  |
| — Quelle           | différence      | apporte-t-elle    |               | par         | rapport         | aux approches | existantes?      |
| 3. Expérimentation |                 |                   | et            | analyse     |                 |               |                  |
L’expérimentation est essentielle pour évaluer l’approche proposée. Le protocole doit être décrit et justifié avant
| la présentation | des         | résultats. |               |              |            |              |                |
| --------------- | ----------- | ---------- | ------------- | ------------ | ---------- | ------------ | -------------- |
| — Données       | utilisées   | et         | méthode       | permettant   | de         | les obtenir. |                |
| — Requêtes,     | workloads   |            | ou scénarios  |              | étudiés.   |              |                |
| — Variables     | modifiées   |            | et paramètres |              | contrôlés. |              |                |
| — Métriques     | mesurées    |            | et approches  | comparées.   |            |              |                |
| — Conditions    | d’exécution |            | et            | répétitions, | lorsque    | cela         | est pertinent. |
Lorsque c’est possible, comparez l’approche proposée à une ou plusieurs méthodes existantes pertinentes
(baselines). Si aucune comparaison directe n’est possible, justifiez ce choix et définissez une évaluation adaptée à
| la question | étudiée. |     |     |     |     |     |     |
| ----------- | -------- | --- | --- | --- | --- | --- | --- |
Les résultats doivent être interprétés, pas seulement présentés. Expliquez dans quelles conditions
l’approche fonctionne ou échoue, quels paramètres influencent les observations, si les résultats confirment ou
contredisent l’hypothèse initiale et quelles sont les limites de l’étude. Une approche qui ne surpasse pas les
références peut donner lieu à un travail de qualité si les résultats sont correctement mesurés et expliqués.
1

| 4. Utilisation |     |     | des outils | d’IA |     |     |     |
| -------------- | --- | --- | ---------- | ---- | --- | --- | --- |
Les outils d’IA générative sont autorisés, y compris comme composant de l’approche proposée pour résoudre le
| problème | étudié. | Leur | utilisation | doit | être | déclarée dans | le rapport. |
| -------- | ------- | ---- | ----------- | ---- | ---- | ------------- | ----------- |
— Indiquezlesoutilsutilisésetleursrôles:recherched’idées,conception,programmation,explication,correction,
| génération |     | ou autre. |     |     |     |     |     |
| ---------- | --- | --------- | --- | --- | --- | --- | --- |
— Précisez les éléments produits par l’IA qui ont été repris, modifiés ou rejetés.
— Sil’IAfaitpartiedelasolution,décrivezunpipeline explicite:étapessuccessives,entréesetsorties,consignes,
| vérifications |     | et critères |     | d’acceptation. |     |     |     |
| ------------- | --- | ----------- | --- | -------------- | --- | --- | --- |
— Une simple requête à l’IA (one-shot) ne constitue pas, à elle seule, une approche élaborée.
— Vous devez comprendre et pouvoir justifier le fonctionnement de l’approche, y compris lorsque certains de ses
| composants |     | utilisent | une | IA. |     |     |     |
| ---------- | --- | --------- | --- | --- | --- | --- | --- |
5. Livrables
Les livrables doivent être envoyés par mail, en un seul envoi par groupe, au plus tard le 18 décembre.
| L’envoi | doit | contenir | :   |     |     |     |     |
| ------- | ---- | -------- | --- | --- | --- | --- | --- |
1. Un rapport rédigé sous la forme d’un article de recherche, d’au moins 6 pages, en mise en page à deux
colonnes. Il présente le problème, l’état de l’art, l’approche proposée, le protocole expérimental, les résultats,
| leur  | analyse     | et  | les limites.  |            |     |             |     |
| ----- | ----------- | --- | ------------- | ---------- | --- | ----------- | --- |
| 2. Le | code source |     | de l’approche | développée |     | ou adaptée. |     |
3. Le code de l’expérimentation : scripts d’exécution, de mesure et d’analyse des résultats.
4. Les données utilisées ou les instructions précises permettant de les obtenir, ainsi que les éléments nécessaires
| à la | reproduction |     | des expériences. |     |     |     |     |
| ---- | ------------ | --- | ---------------- | --- | --- | --- | --- |
6. Évaluation
L’évaluation porte principalement sur la pertinence de l’approche proposée et la qualité de son évaluation
expérimentale. Il n’est pas nécessaire de découvrir une solution entièrement nouvelle ni de surpasser toutes les
| méthodes        | existantes. |                  |               |                     |        |                 |                        |
| --------------- | ----------- | ---------------- | ------------- | ------------------- | ------ | --------------- | ---------------------- |
| — Compréhension |             |                  | et précision  | du problème.        |        |                 |                        |
| — Qualité       | de          | l’état           | de l’art      | et justification    |        | de l’approche   | proposée.              |
| — Pertinence    |             | de l’approche    |               | et clarté           | de son | fonctionnement. |                        |
| — Rigueur       | et          | reproductibilité |               | du protocole        |        | expérimental.   |                        |
| — Qualité       | des         | résultats,       | de            | leur interprétation |        | et de           | l’analyse des limites. |
| — Transparence  |             | sur              | l’utilisation | des                 | outils | d’IA.           |                        |
| Question        | centrale    |                  | du projet     |                     |        |                 |                        |
« Quelle approche proposons-nous pour résoudre ce problème, qu’apporte-t-elle par rapport à l’existant, dans
quelles conditions fonctionne-t-elle, dans quelles conditions échoue-t-elle, et pourquoi? »
Le projet est avant tout une étude expérimentale. Une approche peut être intéressante même si elle ne surpasse
pas les méthodes existantes, à condition que sa conception et son évaluation soient rigoureuses.
2