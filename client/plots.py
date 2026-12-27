import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


def plot_genre_distribution(report, top_n=None, figsize=None):
    distribution = report["genre_distribution"]

    if not distribution:
        raise ValueError("Genre distribution is empty.")

    # Sort genres by probability (highest first)
    sorted_genres = sorted(
        distribution.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Normalize probabilities to ensure they sum to 100%
    total = sum(probability for _, probability in sorted_genres)

    if total <= 0:
        raise ValueError("Genre probabilities must have a positive sum.")

    sorted_genres = [
        (genre, probability / total * 100)
        for genre, probability in sorted_genres
    ]

    if top_n is not None:
        sorted_genres = sorted_genres[:top_n]

    genres = [genre.replace("_", " ").title() for genre, _ in sorted_genres]
    percentages = [percentage for _, percentage in sorted_genres]

    if figsize is None:
        figsize = (10, max(4, len(genres) * 0.55))

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.barh(
        genres,
        percentages,
        height=0.65
    )

    # Highest probability at the top
    ax.invert_yaxis()

    # Display percentages next to each bar
    for bar, percentage in zip(bars, percentages):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{percentage:.1f}%",
            va="center",
            fontsize=10
        )

    ax.set_title(
        f"Genre Distribution - {Path(report['song']).stem.replace('_', ' ')}",
        fontsize=14,
        pad=15
    )

    ax.set_xlabel("Probability (%)")
    ax.set_xlim(0, max(percentages) * 1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.show()

    return fig, ax

def plot_song_timeline(
    report,
    min_label_seconds=12,
    figsize=(18, 4)
):
    genre_periods = report["genre_periods"]

    # Flatten all genre periods into one chronological list
    periods = []

    for genre, genre_segments in genre_periods.items():
        for segment in genre_segments:
            periods.append({
                "genre": genre,
                "start": segment["start"],
                "end": segment["end"]
            })

    if not periods:
        raise ValueError("No genre periods found.")

    periods.sort(key=lambda period: period["start"])

    # Get genres and assign colors
    genres = sorted(set(period["genre"] for period in periods))

    cmap = plt.get_cmap("tab10")

    colors = {
        genre: cmap(i % 10)
        for i, genre in enumerate(genres)
    }

    fig, ax = plt.subplots(figsize=figsize)

    # Draw each genre period
    for period in periods:

        genre = period["genre"]
        start = period["start"]
        end = period["end"]
        duration = end - start

        color = colors[genre]

        ax.barh(
            y=0,
            width=duration,
            left=start,
            height=0.55,
            color=color,
            edgecolor="white",
            linewidth=1
        )

        # Add genre label when there is enough space
        if duration >= min_label_seconds:
            ax.text(
                start + duration / 2,
                0,
                genre.replace("_", " ").title(),
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold"
            )

    # Get timestamps for all genre transitions
    duration = report["duration"]

    boundaries = sorted(set(
        [period["start"] for period in periods] + [duration]
    ))

    # Format seconds as MM:SS
    def format_time(seconds):
        seconds = int(round(seconds))
        minutes, seconds = divmod(seconds, 60)
        return f"{minutes}:{seconds:02d}"

    ax.set_xticks(boundaries)
    ax.set_xticklabels(
        [format_time(t) for t in boundaries],
        rotation=45,
        ha="right"
    )

    # Title
    song_name = Path(report["song"]).stem.replace("_", " ")

    ax.set_title(
        f"Song Breakdown - {song_name}",
        fontsize=14,
        pad=15
    )

    ax.set_xlabel("Time (MM:SS)", labelpad=10)

    # Remove unnecessary y-axis elements
    ax.set_yticks([])
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlim(0, duration)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    # Create a legend
    legend_handles = [
        mpatches.Patch(
            color=colors[genre],
            label=genre.replace("_", " ").title()
        )
        for genre in genres
    ]

    ax.legend(
        handles=legend_handles,
        title="Predicted Genres",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=min(len(genres), 5),
        frameon=False
    )

    plt.subplots_adjust(bottom=0.35)
    plt.show()

    return fig, ax