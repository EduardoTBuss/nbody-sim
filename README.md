# nbody-sim — Simulador Gravitacional de N Corpos

> Simulador gravitacional de N corpos escrito do zero em Python + NumPy, cujo núcleo
> é um **integrador numérico plugável** validado por **leis de conservação**. A tese do
> projeto: *qual integrador você usa importa mais que a precisão por passo* — Euler
> explícito faz órbitas espiralarem, integradores simpléticos conservam energia para sempre.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243)
![tests](https://img.shields.io/badge/tests-35%20passed-success)
![integrators](https://img.shields.io/badge/integrators-Euler%20%7C%20Verlet%20%7C%20RK4-orange)

---

## A figura-assinatura

![Deriva de energia por integrador](experiments/energy_drift_comparison.png)

**A mesma órbita Sol-Terra (excêntrica, e ≈ 0,19), o mesmo passo `dt`, ~400 órbitas —
só muda o integrador.** O eixo vertical é a deriva relativa de energia
$|\Delta E / E_0|$ em escala logarítmica:

- **Euler explícito (vermelho)** cresce de forma **secular e monotônica** até ~91% —
  cada passo injeta energia espúria na órbita, que **espirala para fora**. É o que
  acontece num simulador ingênuo. Não é um erro de implementação: é uma propriedade
  estrutural do método.
- **Euler semi-implícito e Leapfrog (laranja/azul)** são **simpléticos**: o erro de
  energia fica **limitado e oscilante** em torno do valor verdadeiro, sem deriva
  acumulada — para sempre. Leapfrog (2ª ordem) tem uma banda de erro muito menor que
  o Euler semi-implícito (1ª ordem).
- **RK4 (verde)** é o mais preciso a curto prazo (4ª ordem), mas **não é simplético**:
  uma deriva secular lenta se infiltra e, em integrações muito longas, ele acaba
  perdendo para os esquemas simpléticos.

Esse é o argumento central do projeto, tornado visível. O resto do código existe para
sustentar essa figura com rigor.

### A visualização (Pygame, "space-grade")

| Sistema interno (Sol → Marte) | Sistema completo (até Netuno) |
|:---:|:---:|
| ![Visão interna](assets/screenshot.png) | ![Visão completa](assets/screenshot_full.png) |

![Órbitas animadas](assets/orbits.gif)

---

## O que é / por que é interessante

A maioria dos simuladores gravitacionais "de fim de semana" usa Euler explícito porque
é o método óbvio: atualize posição com a velocidade, atualize velocidade com a
aceleração. O problema é que **as órbitas espiralam** — a energia cresce sem limite e a
simulação mente sobre a física depois de algumas dezenas de órbitas.

Este projeto trata o **integrador temporal** como o objeto de estudo de primeira classe.
Os quatro esquemas (Euler explícito, Euler semi-implícito, Leapfrog/Velocity-Verlet, RK4)
vivem atrás de uma interface comum e podem ser trocados em **uma linha** — ou ao vivo, com
uma tecla, dentro da visualização. Isso permite *comparar* simplético vs. não-simplético
em vez de só afirmar a diferença, e usar as **leis de conservação** (energia, momento
linear, momento angular, centro de massa) como critério objetivo de corretude.

O resultado é validado em dois marcos: o sistema Sol-Terra analítico (Marco 1) e o
**Sistema Solar real**, com efemérides da NASA JPL Horizons na época J2000 (Marco 2).

---

## Fundamentação teórica

### 1. Gravitação e o sistema de EDOs

A força gravitacional sobre o corpo $i$ devida aos demais (lei de Newton) gera a
aceleração

$$
\mathbf{a}_i \;=\; \frac{\mathbf{F}_i}{m_i}
\;=\; G \sum_{j \neq i} m_j \, \frac{\mathbf{r}_j - \mathbf{r}_i}{\lVert \mathbf{r}_j - \mathbf{r}_i \rVert^{3}}.
$$

Cada corpo é descrito por posição e velocidade. Escrevendo o estado como
$\mathbf{y} = (\mathbf{x}, \mathbf{v})$, o problema vira um **sistema de EDOs de 1ª ordem**:

$$
\dot{\mathbf{x}} = \mathbf{v}, \qquad \dot{\mathbf{v}} = \mathbf{a}(\mathbf{x}).
$$

É exatamente essa forma que os integradores recebem: uma função
`accel_fn(pos) -> acc` que avalia $\mathbf{a}(\mathbf{x})$, e nada mais. O integrador
nunca sabe qual é a lei de força.

### 2. Nondimensionalização AU / ano / M☉ e por que G = 4π²

Trabalhar em SI carrega a incerteza de medida de $G$ e números gigantescos. Adotamos o
sistema **astronômico**: comprimento em unidades astronômicas (AU), tempo em anos, massa
em massas solares (M☉). Nesse sistema $G$ deixa de ser uma constante medida e vira um
número **exato**.

Pela 3ª lei de Kepler, uma órbita circular de raio $a$ em torno de uma massa $M$ tem
período

$$
T^2 = \frac{4\pi^2}{G\,M}\, a^3.
$$

Por definição das nossas unidades, a Terra orbita com $a = 1\,\text{AU}$, $T = 1\,\text{ano}$
e o Sol tem $M = 1\,\text{M}_\odot$. Substituindo:

$$
1 = \frac{4\pi^2}{G \cdot 1} \cdot 1 \;\;\Longrightarrow\;\; \boxed{G = 4\pi^2}.
$$

Consequência prática: a velocidade orbital circular a 1 AU é exatamente
$v_\text{circ} = \sqrt{G M / r} = 2\pi$ AU/ano, e a órbita da Terra **fecha em $t = 1$
ano** por construção. Toda constante mora em [`src/units.py`](src/units.py) — nenhum
número mágico vaza para o resto do código.

### 3. Softening ε — domando a singularidade 1/r²

A força newtoniana $\propto 1/r^2$ diverge quando dois corpos se aproximam
($r \to 0$): um encontro próximo gera uma aceleração arbitrariamente grande que
"explode" o integrador. A solução padrão é o **softening de Plummer**: substituir o
denominador singular por um regularizado,

$$
\mathbf{a}_i \;=\; G \sum_{j \neq i} m_j \, \frac{\mathbf{r}_j - \mathbf{r}_i}{\bigl(\lVert \mathbf{r}_j - \mathbf{r}_i \rVert^{2} + \varepsilon^{2}\bigr)^{3/2}}.
$$

Com $\varepsilon > 0$ a força é limitada por baixo para separações menores que
$\varepsilon$; com $\varepsilon = 0$ recupera-se a gravidade newtoniana exata. O
potencial usado nos diagnósticos usa a mesma $\sqrt{r^2 + \varepsilon^2}$, de modo que
força e energia permanecem mutuamente consistentes (ver gradient check abaixo). Os
marcos do Sistema Solar rodam com $\varepsilon = 0$ (newtoniano exato); o softening
existe para cenários densos.

### 4. Integradores simpléticos vs. não-simpléticos

O fluxo do sistema hamiltoniano de N corpos **preserva a estrutura simplética** do
espaço de fase (o volume de Liouville, a 2-forma $\sum dp \wedge dq$). Um integrador é
**simplético** quando seu mapa de um passo também preserva essa estrutura. A consequência
profunda: um integrador simplético resolve *exatamente* um hamiltoniano vizinho
(hamiltoniano sombra, *shadow Hamiltonian*) que difere do verdadeiro por $O(\Delta t^p)$.
Por isso a energia da simulação **oscila em torno do valor verdadeiro com amplitude
limitada para sempre**, em vez de derivar.

Um integrador **não-simplético** não tem essa proteção: o erro de energia se acumula de
forma **secular** (monotônica), mesmo que cada passo individual seja muito preciso.

| Esquema | Ordem global | Simplético? | Comportamento da energia |
|---|:---:|:---:|---|
| Euler explícito | $O(\Delta t)$ | não | deriva secular, espirala para fora |
| Euler semi-implícito | $O(\Delta t)$ | sim | limitada (banda larga) |
| **Leapfrog / Velocity-Verlet** (default) | $O(\Delta t^2)$ | sim | limitada e oscilante (banda estreita) |
| RK4 | $O(\Delta t^4)$ | não | minúscula a curto prazo, deriva secular lenta |

A diferença entre o Euler explícito e o semi-implícito é **uma única linha**: o
semi-implícito usa a velocidade *já atualizada* para mover a posição. Essa troca trivial
é o que torna o esquema simplético — um exemplo didático perfeito de que a *estrutura* do
método, não só a ordem, governa o comportamento de longo prazo.

**Leapfrog em forma kick-drift-kick** (o integrador default):

$$
\begin{aligned}
\mathbf{v}_{n+1/2} &= \mathbf{v}_n + \tfrac{1}{2}\,\mathbf{a}(\mathbf{x}_n)\,\Delta t && \text{(meio chute)}\\
\mathbf{x}_{n+1} &= \mathbf{x}_n + \mathbf{v}_{n+1/2}\,\Delta t && \text{(deriva completa)}\\
\mathbf{v}_{n+1} &= \mathbf{v}_{n+1/2} + \tfrac{1}{2}\,\mathbf{a}(\mathbf{x}_{n+1})\,\Delta t && \text{(meio chute)}
\end{aligned}
$$

O esquema é **simétrico no tempo** (reversível) e simplético; o erro local é
$O(\Delta t^3)$, o global $O(\Delta t^2)$. Por que RK4, com erro por passo muito menor,
acaba perdendo? Porque sua deriva, embora lenta, é **secular**: cresce sem limite com o
número de períodos. A energia limitada do Leapfrog ganha de qualquer deriva monotônica em
horizontes longos — exatamente o que a figura-assinatura mostra.

### 5. Conservação como teste de corretude

Num sistema isolado, momento linear $\mathbf{P}$, centro de massa e momento angular
$\mathbf{L}$ se conservam por **simetria** (invariância translacional/rotacional da lei de
força), **independentemente** do erro de discretização — então qualquer integrador
sensato deve preservá-los até a precisão de máquina. A energia $E = T + U$ é o teste mais
fino, pois separa simpléticos de não-simpléticos. Esses quatro invariantes são medidos a
cada passo em [`src/diagnostics.py`](src/diagnostics.py) e usados como asserts de
validação nos experimentos e na suíte de testes.

Como prova de que força e potencial são mutuamente consistentes, há um **gradient check**:
verificar que $\mathbf{a}_i = -\tfrac{1}{m_i}\nabla_{\mathbf{r}_i} U$ por diferenças
finitas centrais. Erro máximo medido **< 1e-7** no caso newtoniano ($\varepsilon = 0$) e
**< 1e-6** com softening ($\varepsilon > 0$) — confirmando que força e potencial usam a
mesma $\sqrt{r^2 + \varepsilon^2}$ também no regime regularizado.

---

## Arquitetura

Layout **Structure-of-Arrays (SoA)**, pronto para 3D ($z = 0$ no plano para problemas
planares): `pos[N,3]` (AU), `vel[N,3]` (AU/ano), `mass[N]` (M☉). SoA mantém os arrays
contíguos e permite que toda a física seja expressa por **broadcasting NumPy**, sem
laços Python sobre pares de partículas.

| Módulo | Responsabilidade |
|---|---|
| [`src/units.py`](src/units.py) | Sistema de unidades AU/ano/M☉, $G = 4\pi^2$ exato, massas planetárias (JPL DE440), conversões SI. Única fonte de verdade — sem números mágicos no resto do código. |
| [`src/forces.py`](src/forces.py) | Acelerações gravitacionais $O(N^2)$ totalmente vetorizadas (tensor de diferenças `[N,N,3]` por broadcasting) com softening de Plummer. |
| [`src/integrators.py`](src/integrators.py) | **Integrador plugável** atrás de interface comum (`Integrator.step`). Euler explícito, Euler semi-implícito, Leapfrog (default), RK4. `get_integrator(name)` seleciona por nome. |
| [`src/diagnostics.py`](src/diagnostics.py) | Quantidades conservadas: energia $T+U$, momento linear $\mathbf{P}$, centro de massa, momento angular $\mathbf{L}$. São os critérios de corretude. |
| [`src/simulation.py`](src/simulation.py) | Motor de simulação (`simulate`) + `State` e `History`. **Desacoplado de qualquer render** — só conhece estado, integrador e lei de força. |
| [`src/initial_conditions.py`](src/initial_conditions.py) | Construtores de cenários (ex.: `sun_earth`), com balanceamento de momento e recentragem no CM. |
| [`src/data_loader.py`](src/data_loader.py) | Efemérides reais do Sistema Solar via JPL Horizons (astroquery), convertidas para unidades internas, **cache em `.npz`** + fallback offline embutido. |
| [`src/render.py`](src/render.py) | Visualização Pygame 2D. **100% desacoplada da física** — cada posição desenhada vem do motor existente, nunca reimplementa gravidade. |

O design central é o **integrador plugável**. A interface é deliberadamente mínima:

```python
Integrator.step(pos, vel, mass, dt, accel_fn) -> (pos_new, vel_new)
```

onde `accel_fn(pos) -> acc[N,3]` é um callback. O integrador não conhece a lei de força,
o que permite trocar o esquema sem tocar na física e dirige o experimento comparativo.

---

## Como rodar

### Instalação

```bash
pip install -r requirements.txt
```

NumPy e Matplotlib são obrigatórios. `astroquery` (Horizons), `pygame` (visualização),
`pillow` (export GIF), `hypothesis` (testes property-based) são opcionais — o código
degrada com elegância quando ausentes (fallback offline, mensagens claras, skips).

> Rode tudo a partir da **raiz do repositório**. Os scripts também aceitam execução
> direta (`python experiments/arquivo.py`), mas `python -m experiments.arquivo` é o
> caminho recomendado.

### Marco 1 — Sol-Terra (Leapfrog, 10 anos)

```bash
python -m experiments.marco1_two_body
```

Integra a órbita circular Sol-Terra com Leapfrog, imprime os números de validação
(período medido, deriva de energia Leapfrog vs. Euler, conservação de P/CM/L) e salva
`experiments/energia_marco1.png`.

### Marco 2 — Sistema Solar real (JPL Horizons, 100 anos)

```bash
python -m experiments.marco2_solar_system
```

Carrega Sol + 8 planetas na época **J2000** via Horizons, converte para AU/ano/M☉ e
integra 100 anos com Leapfrog. Particularidades:

- **Cache:** a 1ª execução consulta o Horizons e grava
  `data/cache/solar_system_J2000.npz`; execuções seguintes carregam do cache e **não
  tocam a rede** (use `force_refresh=True` para reconsultar).
- **Fallback offline:** sem `astroquery`/rede, usa vetores J2000 *aproximados* embutidos
  (sinalizados no stdout; não são *ephemeris-grade*) — a simulação roda em qualquer lugar.
- Salva `experiments/marco2_solar_system.png` (órbitas + deriva de energia) e a história
  de trajetória `data/cache/marco2_trajectory.npz` para o renderer.

### Experimento-assinatura — deriva de energia dos 4 integradores

```bash
python -m experiments.energy_drift_comparison
```

Integra a **mesma** órbita Sol-Terra excêntrica por ~400 órbitas com os quatro esquemas e
plota $|\Delta E / E_0|(t)$ em log-y. Gera a figura do topo,
`experiments/energy_drift_comparison.png`.

### Visualização (Pygame)

```bash
python -m experiments.visualize                  # integração ao vivo (default)
python -m experiments.visualize --mode replay    # reproduz a trajetória em cache
python -m experiments.visualize --view full      # sistema completo (até Netuno)
python -m experiments.visualize --integrator rk4 # inicia com outro integrador
```

No modo **live**, um passo do motor por (sub)quadro a partir do estado do `data_loader`;
trocar o integrador com `I` deixa você *assistir* a estabilidade simplética vs.
não-simplética divergir no leitor de energia do HUD ao vivo. O modo **replay** reproduz
`data/cache/marco2_trajectory.npz` (cai para live se o cache não existir).

**Controles:**

| Tecla | Ação | Tecla | Ação |
|---|---|---|---|
| `SPACE` | pausar / retomar | `T` | alternar trails |
| `+` / `-` | acelerar / desacelerar tempo | `L` | alternar rótulos |
| `I` | ciclar integrador (euler→semi→leapfrog→rk4) | `C` | limpar trails |
| `V` | alternar visão interna / completa | `R` | resetar simulação |
| scroll | zoom | arrastar | pan |
| `H` | overlay de controles | `ESC` / `Q` | sair |

**Captura headless** (sem display — usada para gerar as imagens do README):

```bash
python -m experiments.visualize --headless --frames 360 --substeps 40 \
    --view full --screenshot assets/screenshot_full.png --gif assets/orbits.gif
```

### Testes

```bash
python -m pytest tests/ -q
```

**35 testes.** Cobrem: gradient check do núcleo (força = $-\nabla U$/m, com e sem
softening), conservação
parametrizada nos 4 integradores, problema de dois corpos, golden/regressão por hash,
testes baseados em propriedades com Hypothesis, e o loader offline. (`test_smoke.py`
também roda como script: `python tests/test_smoke.py`.)

---

## Validação / Resultados

Todos os números abaixo são **medidos** pelos scripts deste repositório.

### Gradient check do núcleo
$\mathbf{a} = -\tfrac{1}{m}\nabla U$ por diferenças finitas centrais — erro máximo
**< 1e-7**. Prova que `forces.py` e `diagnostics.py` são mutuamente consistentes.

### Marco 1 — Sol-Terra, Leapfrog, 10 anos
| Métrica | Valor medido |
|---|---|
| Período orbital | 1.000021 ano (erro **0,002%**) |
| Deriva de energia $|\Delta E/E_0|$ máx | **6,3e-10**, sem crescimento secular |
| Momento linear, CM, momento angular | conservados na precisão de máquina |

### Marco 2 — Sistema Solar real (Horizons, 100 anos)
| Planeta | Período medido | Período real | Erro |
|---|---:|---:|---:|
| Mercúrio | 0,241 | 0,2408 | 0,05% |
| Vênus | 0,615 | 0,6152 | 0,002% |
| Terra | 1,000 | 1,0000 | 0,005% |
| Marte | 1,880 | 1,8808 | 0,04% |

Conservação: $|\Delta E/E|$ máx **3,5e-7** (limitada, sem deriva secular); momento angular
e baricentro na precisão de máquina.

### Experimento-assinatura — deriva de energia (~400 órbitas)
| Integrador | Ordem | Simplético | $|\Delta E/E_0|$ final |
|---|:---:|:---:|---:|
| Euler explícito | 1 | não | **0,91** (espirala para fora) |
| Euler semi-implícito | 1 | sim | 2,5e-3 (limitado) |
| Leapfrog / Verlet | 2 | sim | 7,5e-6 (limitado) |
| RK4 | 4 | não | 2,9e-7 (ótimo a curto prazo; deriva secular lenta) |

### Suíte de testes
**35 passed** — conservação parametrizada (4 integradores), dois corpos, golden por hash,
property-based (Hypothesis), loader offline.

---

## Roadmap / próximos passos

O núcleo está validado; os próximos marcos *ainda não estão implementados* e definem a
direção do projeto:

- **Marco 4 — Sandbox interativo:** cenários de *gravity assist*, pontos de Lagrange,
  edição de condições iniciais ao vivo.
- **Marco 5 — Barnes-Hut $O(N \log N)$:** árvore octal para escalar de dezenas para
  **milhares** de corpos, superando o gargalo $O(N^2)$ da soma direta.
- **Marco 6 — Correção relativística pós-newtoniana:** termo de 1ª ordem PN para
  reproduzir a **precessão do periélio de Mercúrio** (43"/século) — o teste clássico
  que a gravidade newtoniana pura não captura.

### Limitações e dívidas técnicas conhecidas

- A soma de força é $O(N^2)$ e materializa o tensor `[N,N,3]`: ótima para N pequeno
  (os marcos atuais), mas inviável para milhares de corpos até o Marco 5.
- O Leapfrog faz **duas** avaliações de força por passo; a reutilização da segunda como
  primeira do passo seguinte foi deixada de fora por clareza (micro-otimização pendente).
- Passo de tempo **fixo**; não há controle adaptativo de erro nem timestep individual por
  corpo (relevante para sistemas com escalas de tempo muito díspares).
- O fallback offline do `data_loader` é **aproximado** (não *ephemeris-grade*): bom para
  rodar em qualquer máquina, mas os números *ephemeris-grade* exigem a consulta ao
  Horizons.

---

## Créditos / licença

- **Dados de efemérides:** NASA JPL Horizons (via `astroquery`), época J2000.
- **Massas planetárias:** JPL planetary GM (DE440) / GM☉ — constantes físicas, **não**
  derivadas da consulta de estado do Horizons (que retorna só cinemática).

Projeto de portfólio — Eduardo, Engenharia de Computação.
