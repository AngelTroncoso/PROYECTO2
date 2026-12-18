# Plan de visualización y mejora del frontend — 2026

**Aplicación:** TikTok Analytics Platform (Streamlit + Plotly)  
**Fecha de referencia:** 18 de diciembre de 2026  
**Propósito:** orientar una evolución visual clara, accesible y mantenible del dashboard sin cambiar la lógica del pipeline de clasificación.

> Las funciones de Streamlit evolucionan. Antes de implementar cada propuesta, confirmar que la versión fijada en `requirements.txt` la soporta; algunas APIs descritas aquí requieren una versión reciente.

## 1. Lectura rápida del frontend actual

La interfaz ya tiene una identidad reconocible: fondo oscuro, acentos cian y fucsia, tarjetas de métricas y gráficas Plotly. El flujo funcional cubre carga de CSV, EDA, ingeniería, entrenamiento, evaluación, exportación y predicción, organizado en seis pestañas dentro de `app.py`.

Las oportunidades principales son reducir la saturación de efectos neon, dar más prioridad a las acciones y resultados, reforzar contraste y legibilidad, y hacer que el flujo de trabajo sea fácil de seguir en pantallas pequeñas. La guía recomienda conservar el carácter de marca, pero usar el color y la animación con más intención.

## 2. Objetivos de diseño

- **Orientación:** mostrar en qué etapa está el usuario y qué necesita hacer a continuación.
- **Jerarquía:** destacar resultados y acciones principales; dejar configuración avanzada como secundaria.
- **Lectura analítica:** mantener escalas, etiquetas, leyendas y colores consistentes entre gráficos.
- **Accesibilidad:** no depender solo del color, respetar movimiento reducido y mantener foco visible.
- **Adaptabilidad:** probar el dashboard en escritorio, tablet y móvil, con tablas y gráficos que sigan siendo legibles.
- **Confianza:** exponer el estado de carga, el origen del dataset y las definiciones de métricas.

## 3. Sistema visual recomendado

### Paleta

Mantener una base oscura, pero evitar gradientes brillantes en cada componente:

| Uso | Token sugerido | Aplicación |
|---|---|---|
| Fondo principal | `#0B0D12` | Lienzo general |
| Superficie | `#141821` | Paneles y tarjetas |
| Superficie elevada | `#1B2230` | Controles y elementos seleccionados |
| Texto principal | `#F4F6FA` | Títulos y valores |
| Texto secundario | `#A8B0BF` | Ayuda, ejes y descripciones |
| Acento fucsia | `#FE2C55` | Acción principal y clase positiva |
| Acento cian | `#25F4EE` | Enlaces y datos secundarios |
| Éxito / advertencia / error | tonos semánticos con contraste | Estados, siempre con texto o icono además del color |

Comprobar contraste de texto, controles y estados con WCAG 2.2 AA. Para gráficos, ofrecer etiquetas, patrones o formas además del color cuando sea necesario distinguir series.

### Tipografía y espaciado

- Usar una escala corta: título de página, título de sección, texto base y ayuda.
- Evitar textos pequeños en leyendas y métricas; dar preferencia a nombres descriptivos y unidades explícitas.
- Adoptar una escala de espaciado coherente (por ejemplo, múltiplos de 4 u 8 px).
- Reducir bordes luminosos, sombras y animaciones a estados interactivos concretos.
- Mantener estados `hover`, `focus`, `active` y `disabled` visibles y consistentes.

## 4. Organización de la experiencia

### Navegación por etapas

Las seis pestañas actuales pueden conservarse en una primera iteración. Añadir un encabezado de contexto y un indicador textual de etapa: **Datos → Explorar → Preparar → Entrenar → Evaluar → Exportar / Predecir**. En una revisión posterior, considerar navegación multipágina con `st.Page` y `st.navigation` si se necesita más espacio vertical o URLs directas a cada etapa.

No ocultar la carga del CSV en una navegación difícil de descubrir. Mostrar un resumen persistente del dataset activo (nombre, filas, columnas y variable objetivo) cerca del encabezado o en la barra lateral.

### Inicio y estado vacío

- Cuando no hay datos, mostrar una llamada a la acción para cargar CSV, requisitos del archivo y un acceso al dataset de ejemplo.
- Tras la carga, mostrar una vista previa pequeña, clases detectadas y avisos de calidad de datos.
- Deshabilitar o explicar las acciones que aún no se pueden ejecutar.
- En errores, indicar qué ocurrió y el siguiente paso útil; evitar mensajes técnicos sin contexto.

### Dashboard de evaluación

En evaluación, poner arriba el modelo campeón y las métricas prioritarias con nombre, valor, unidad y una breve explicación. Presentar matriz de confusión y curva ROC/precision-recall con títulos y ejes completos. Mantener comparación con modelos alternativos en una sección secundaria.

Las métricas deben identificar claramente el conjunto de datos evaluado (validación o test), el umbral usado y la clase positiva. No presentar una métrica sin explicar su significado cuando pueda inducir a una interpretación equivocada.

## 5. Visualización analítica

| Sección | Recomendación |
|---|---|
| Calidad de datos | Resumen de faltantes por columna, ordenado de mayor a menor; mostrar conteo y porcentaje. |
| Balance de clases | Barras con cantidad y porcentaje; conservar una leyenda textual para clases. |
| Distribuciones | Histogramas con unidades y límites legibles; permitir selección de variables sin saturar la pantalla. |
| Correlación | Heatmap con escala centrada en cero, etiquetas legibles y explicación de correlación; limitar columnas o permitir selección. |
| Matriz de confusión | Etiquetar filas/columnas como real/predicho, incluir conteos y, si aporta, porcentajes. |
| Importancia de variables | Barras horizontales ordenadas, nombres completos accesibles y nota sobre el método de importancia. |
| Curvas ROC / PR | Mostrar línea base o referencia, ejes con rangos claros y métricas resumidas junto al gráfico. |
| Predicciones | Tabla con columnas nombradas, probabilidades formateadas y filtros; destacar incertidumbre sin codificarla solo con color. |

Evitar gráficos 3D y efectos decorativos que no ayuden a responder una pregunta. Preferir pequeñas comparaciones alineadas y consistentes. En Plotly, reutilizar una función de tema para fondos, tipografía, grid, márgenes, colores y hover.

## 6. Interacción y estados

- Usar `st.status` para trabajos largos con etapas concretas (preparación, entrenamiento, evaluación), manteniendo mensajes de error y éxito comprensibles.
- Reservar `st.spinner` para esperas breves y sin etapas observables.
- Usar selección de puntos o regiones en gráficos solo cuando provoque una acción útil, como filtrar una tabla. La selección debe tener una alternativa accesible.
- Usar `st.dataframe` con `column_config` para nombres, formatos numéricos, unidades, enlaces y barras de progreso. No esconder información sensible esperando que una columna oculta sea inaccesible.
- Usar `st.fragment` en zonas interactivas costosas si una interacción local no necesita volver a ejecutar toda la página; validar primero con la versión fijada.
- Añadir una opción de “Restablecer filtros” cuando se incorporen filtros que afecten varios gráficos.

## 7. Accesibilidad, móvil y movimiento

- Verificar contraste AA y foco de teclado en widgets, enlaces, botones y navegación.
- No eliminar el encabezado accesible sin ofrecer una navegación equivalente y clara.
- Añadir texto alternativo o descripciones a los gráficos, por ejemplo mediante el parámetro `alt` de los comandos compatibles.
- Asegurar que estados de clase, errores y selección se entiendan sin distinguir rojo de cian.
- Respetar `prefers-reduced-motion`; desactivar pulso y transiciones no esenciales para usuarios que lo soliciten.
- Probar con teclado, lector de pantalla y zoom del navegador; verificar que no haya scroll horizontal innecesario en anchos pequeños.
- En móvil, mostrar gráficos uno por fila, simplificar controles y reducir el ancho de tablas con selección de columnas.

## 8. Rendimiento percibido

- Evitar recalcular entrenamiento cuando cambia un filtro visual. Separar configuración, resultados en sesión y vistas.
- Mantener el caché para datos/modelos solo donde la clave incluya todas las entradas relevantes.
- Mostrar estado y progreso reales del pipeline; no simular porcentajes si no se puede medir el avance.
- Reducir puntos enviados al navegador para gráficos densos y ofrecer agregación o muestreo claramente indicado.
- Usar componentes de gráfico nativos de Streamlit cuando basten; conservar Plotly cuando la interactividad específica aporte valor.

## 9. Plan de implementación sugerido

### Fase 1 — Claridad visual

1. Consolidar colores y estilos en tokens CSS reutilizables.
2. Reducir animaciones repetidas, gradientes de texto y sombras intensas.
3. Revisar títulos, unidades, etiquetas de clase y contraste de gráficos.
4. Mejorar estado vacío, carga y mensajes de error.

### Fase 2 — Flujo analítico

1. Añadir resumen persistente del dataset y etapa actual.
2. Reordenar evaluación: campeón y métricas, matriz de confusión, curvas, comparación y detalles.
3. Aplicar formatos de tabla y formatos de probabilidad coherentes.
4. Hacer que filtros y selecciones se reflejen en vistas relacionadas cuando sea útil.

### Fase 3 — Responsividad y mantenimiento

1. Verificar los puntos de quiebre en escritorio, tablet y móvil.
2. Extraer funciones comunes de construcción y estilo de gráficos.
3. Evaluar navegación multipágina si las pestañas continúan creciendo.
4. Confirmar compatibilidad con las versiones declaradas de Streamlit y Plotly.

## 10. Criterios de aceptación visual

- Un usuario nuevo identifica cómo cargar datos y cuál es el siguiente paso.
- Cada gráfica tiene título, ejes, unidades o explicación pertinente.
- La clase positiva, el conjunto de evaluación y el umbral son visibles al leer las métricas.
- El contenido es utilizable con teclado y no depende únicamente del color o la animación.
- No hay desbordamiento horizontal a ancho móvil para los flujos principales.
- Los estados de carga y error dicen qué está ocurriendo y qué puede hacer el usuario.
- Los estilos compartidos mantienen el mismo color, espaciado y tipografía en todas las etapas.

## 11. Dirección visual aplicada

La portada del dashboard usa el emblema de TikTok como marca principal, con un titular claro y acentos coral y turquesa. Un único indicador PACE de texto resume el recorrido. La página vacía ofrece una instrucción breve para cargar el CSV y sus requisitos; se eliminaron los paneles repetidos de etapas y la lista de iconos decorativos. Los elementos gráficos se dibujan con SVG y CSS local, sin servicios externos, imágenes remotas ni dependencias adicionales.

El logo de TikTok conecta la portada con la plataforma; los gráficos analíticos siguen reservados para comunicar datos y resultados. Un relieve sutil da volumen al emblema y la animación se desactiva cuando el sistema solicita movimiento reducido.

La demo ficticia se genera en memoria con una semilla fija, queda marcada en la interfaz y nunca se confunde con datos reales. Los controles de Random Forest, XGBoost y pliegues de validación cambian la búsqueda ejecutada. La exportación incluye un informe ejecutivo HTML independiente con métricas de prueba, comparación de modelos, configuración, variables influyentes y una advertencia de datos sintéticos cuando corresponde. El informe se puede imprimir o guardar como PDF desde el navegador.

## 12. Documentación de referencia

Documentación oficial consultada el 18 de diciembre de 2026. La disponibilidad exacta depende de la versión instalada en el proyecto.

- [Navegación multipágina con `st.Page` y `st.navigation`](https://docs.streamlit.io/develop/concepts/multipage-apps/page-and-navigation)
- [`st.plotly_chart`: selección, configuración y texto alternativo](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart)
- [`st.dataframe`: tablas interactivas y configuración de columnas](https://docs.streamlit.io/develop/api-reference/data/st.dataframe)
- [`st.status`: estados de procesos largos](https://docs.streamlit.io/develop/api-reference/status/st.status)
- [`st.fragment`: ejecución parcial de la aplicación](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment)
- [Guía para elegir y usar gráficos en Streamlit](https://docs.streamlit.io/develop/concepts/design/charts)
- [WCAG 2.2, W3C](https://www.w3.org/TR/WCAG22/)

## 13. Gamificación basada en resultados

La aplicación añade un panel compacto de misiones desplegable para dar contexto al avance sin llenar la portada de iconos. Se obtienen puntos e insignias por cargar datos, revisar calidad y distribución, entrenar, comparar dos ejecuciones, alcanzar una meta personal de métrica y descargar el informe ejecutivo. La racha representa hitos consecutivos del flujo PACE dentro de la sesión.

El usuario elige Recall, F1, Precisión o Exactitud y fija una meta entre 0,50 y 1,00. El avance se calcula con la métrica del conjunto de prueba. Se guardan hasta cinco ejecuciones exitosas en memoria de sesión para comparar sus cuatro métricas y mostrar si cambió la configuración; los datos de entrenamiento y la configuración no se envían a servicios externos.

En Explorar aparece un índice heurístico de calidad, con su desglose por celdas vacías, filas duplicadas y equilibrio entre dos clases, además de recomendaciones. Es una señal orientativa para revisar el conjunto, no un juicio sobre la calidad del modelo ni una garantía de que los datos sean representativos. Los puntos, insignias, ejecuciones y la marca de descarga son temporales y se reinician al cambiar el dataset.
